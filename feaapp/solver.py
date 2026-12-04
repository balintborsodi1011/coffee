"""
solver.py — 2D stationary solid-mechanics FEM solver.

Matches core.py's BC/load model exactly:

  Displacement BC  (kind='disp')
    → every mesh node belonging to the named selection's physical group gets
      Ux and/or Uy prescribed in the global displacement vector.

  Point Force  (kind='force')
    → Fx, Fy added to load vector at each node in the physical point group.

  Distributed Load  (kind='dist_load')
    → applied on Physical Curves.  For every boundary edge segment on that curve:
      - endpoints p1, p2 (in order of the edge)
      - load at p1 = (q1x,q1y),  load at p2 = (q2x,q2y)  [linearly interpolated
        along the curve using parameter t = arc-length / total-length]
      - consistent nodal forces: F_p1 += (L/6)(2*q_p1 + q_p2),  F_p2 += (L/6)(2*q_p2 + q_p1)
      - if csys=='Local': load components are in (tangent, normal) frame and are
        rotated to global before adding.

Element classes are copied verbatim from core.py.
Sparse matrix assembly via scipy.sparse.
"""
from __future__ import annotations
import sys, traceback, math, bisect
from typing import Optional, List, Dict, Tuple, TYPE_CHECKING

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, csc_matrix, coo_matrix
from scipy.sparse.linalg import spsolve, splu
from .data_model import logger

if TYPE_CHECKING:
    from .kernel import Mesh
    from .data_model import Study

from feaapp.app_globals import DEBUG

# ══════════════════════════════════════════════════════════════════════════════
#  Element classes — verbatim from core.py, adapted to unified Ke(nodes,D,t,g)
# ══════════════════════════════════════════════════════════════════════════════

class TriLinear:
    def dshape_dxi(self, xi, eta):  return np.array([-1., 1., 0.])
    def dshape_deta(self, xi, eta): return np.array([-1., 0., 1.])
    def gauss_quadrature(self, gauss):
        if gauss=='Reduced': return np.array([[1/3,1/3]]), np.array([1.])
        return np.array([[.5,.5],[.5,0.],[0.,.5]]), np.array([1/3,1/3,1/3])
    def _BdetJ(self, nodes, xi, eta):
        dxi=self.dshape_dxi(xi,eta); deta=self.dshape_deta(xi,eta)
        J=np.zeros((2,2))
        for i in range(3):
            J[0,0]+=dxi[i]*nodes[i,0]; J[0,1]+=dxi[i]*nodes[i,1]
            J[1,0]+=deta[i]*nodes[i,0]; J[1,1]+=deta[i]*nodes[i,1]
        detJ=np.linalg.det(J); invJ=np.linalg.inv(J)
        B=np.zeros((3,6))
        for i in range(3):
            dx=invJ[0,0]*dxi[i]+invJ[0,1]*deta[i]; dy=invJ[1,0]*dxi[i]+invJ[1,1]*deta[i]
            B[0,2*i]=dx; B[1,2*i+1]=dy; B[2,2*i]=dy; B[2,2*i+1]=dx
        return B, detJ
    def Ke(self, nodes, D, t, gauss):
        gp,gw=self.gauss_quadrature(gauss); K=np.zeros((6,6))
        for (xi,eta),w in zip(gp,gw):
            B,dJ=self._BdetJ(nodes,xi,eta); K+=0.5*w*t*(B.T@D@B)*abs(dJ)
        return K
    def B_matrix(self, nodes, xi, eta): return self._BdetJ(nodes, xi, eta)
    def shape_functions(self, xi, eta): return np.array([1-xi-eta, xi, eta])
    def stress_at(self, nodes, D, u, xi, eta):
        B,_=self._BdetJ(nodes,xi,eta); return D@(B@u)

class TriQuadratic:
    def dshape_dxi(self,xi,eta):
        return np.array([-3+4*(xi+eta),4*xi-1,0.,4-4*eta-8*xi,4*eta,-4*eta])
    def dshape_deta(self,xi,eta):
        return np.array([-3+4*(xi+eta),0.,4*eta-1,-4*xi,4*xi,4-4*xi-8*eta])
    def gauss_quadrature(self,gauss):
        if gauss=='Reduced': return np.array([[.5,.5],[.5,0.],[0.,.5]]),np.array([1/3,1/3,1/3])
        return (np.array([[1/3,1/3],[3/5,1/5],[1/5,3/5],[1/5,1/5]]),
                np.array([-27/48,25/48,25/48,25/48]))
    def _BdetJ(self,nodes,xi,eta):
        dxi=self.dshape_dxi(xi,eta); deta=self.dshape_deta(xi,eta)
        J=np.zeros((2,2))
        for i in range(6):
            J[0,0]+=dxi[i]*nodes[i,0]; J[0,1]+=dxi[i]*nodes[i,1]
            J[1,0]+=deta[i]*nodes[i,0]; J[1,1]+=deta[i]*nodes[i,1]
        detJ=np.linalg.det(J); invJ=np.linalg.inv(J)
        B=np.zeros((3,12))
        for i in range(6):
            dx=invJ[0,0]*dxi[i]+invJ[0,1]*deta[i]; dy=invJ[1,0]*dxi[i]+invJ[1,1]*deta[i]
            B[0,2*i]=dx; B[1,2*i+1]=dy; B[2,2*i]=dy; B[2,2*i+1]=dx
        return B, detJ
    def Ke(self,nodes,D,t,gauss):
        gp,gw=self.gauss_quadrature(gauss); K=np.zeros((12,12))
        for (xi,eta),w in zip(gp,gw):
            B,dJ=self._BdetJ(nodes,xi,eta); K+=0.5*w*t*(B.T@D@B)*abs(dJ)
        return K
    def B_matrix(self,nodes,xi,eta): return self._BdetJ(nodes,xi,eta)
    def shape_functions(self, xi, eta):
        return np.array([
            (1-xi-eta)*(2*(1-xi-eta)-1), xi*(2*xi-1), eta*(2*eta-1),
            4*xi*(1-xi-eta), 4*xi*eta, 4*eta*(1-xi-eta)])
    def stress_at(self,nodes,D,u,xi,eta):
        B,_=self._BdetJ(nodes,xi,eta); return D@(B@u)

class QuadLinear:
    def dshape_dxi(self,xi,eta):  return 0.25*np.array([eta-1,1-eta,1+eta,-1-eta])
    def dshape_deta(self,xi,eta): return 0.25*np.array([xi-1,-xi-1,xi+1,-xi+1])
    def gauss_quadrature(self,gauss):
        if gauss=='Reduced': return np.array([[0.,0.]]),np.array([4.])
        s=1/np.sqrt(3)
        return np.array([[-s,-s],[s,-s],[s,s],[-s,s]]),np.ones(4)
    def _BdetJ(self,nodes,xi,eta):
        dxi=self.dshape_dxi(xi,eta); deta=self.dshape_deta(xi,eta)
        J=np.zeros((2,2))
        for i in range(4):
            J[0,0]+=dxi[i]*nodes[i,0]; J[0,1]+=dxi[i]*nodes[i,1]
            J[1,0]+=deta[i]*nodes[i,0]; J[1,1]+=deta[i]*nodes[i,1]
        detJ=np.linalg.det(J); invJ=np.linalg.inv(J)
        B=np.zeros((3,8))
        for i in range(4):
            dx=invJ[0,0]*dxi[i]+invJ[0,1]*deta[i]; dy=invJ[1,0]*dxi[i]+invJ[1,1]*deta[i]
            B[0,2*i]=dx; B[1,2*i+1]=dy; B[2,2*i]=dy; B[2,2*i+1]=dx
        return B, detJ
    def Ke(self,nodes,D,t,gauss):
        gp,gw=self.gauss_quadrature(gauss); K=np.zeros((8,8))
        for (xi,eta),w in zip(gp,gw):
            B,dJ=self._BdetJ(nodes,xi,eta); K+=w*t*(B.T@D@B)*abs(dJ)
        return K
    def B_matrix(self,nodes,xi,eta): return self._BdetJ(nodes,xi,eta)
    def shape_functions(self, xi, eta):
        return 0.25*np.array([(1-xi)*(1-eta),(1+xi)*(1-eta),
                              (1+xi)*(1+eta),(1-xi)*(1+eta)])
    def stress_at(self,nodes,D,u,xi,eta):
        B,_=self._BdetJ(nodes,xi,eta); return D@(B@u)

class QuadQuadratic:
    def dshape_dxi(self,xi,eta):
        return np.array([
            (1-eta)*(0.25*xi-0.25)+0.25*(1-eta)*(eta+xi+1),
            -(1-eta)*(-0.25*xi-0.25)-0.25*(1-eta)*(eta-xi+1),
            -(eta+1)*(-0.25*xi-0.25)-0.25*(eta+1)*(-eta-xi+1),
            (eta+1)*(0.25*xi-0.25)+0.25*(eta+1)*(-eta+xi+1),
            -xi*(1-eta), 0.5-0.5*eta**2, -xi*(1+eta), -0.5*(1-eta**2)])
    def dshape_deta(self,xi,eta):
        return np.array([
            (1-eta)*(0.25*xi-0.25)-(0.25*xi-0.25)*(eta+xi+1),
            (1-eta)*(-0.25*xi-0.25)-(-0.25*xi-0.25)*(eta-xi+1),
            -(eta+1)*(-0.25*xi-0.25)+(-0.25*xi-0.25)*(-eta-xi+1),
            -(eta+1)*(0.25*xi-0.25)+(0.25*xi-0.25)*(-eta+xi+1),
            0.5*xi**2-0.5, -2*eta*(0.5*xi+0.5), 0.5-0.5*xi**2, -2*eta*(0.5-0.5*xi)])
    def gauss_quadrature(self,gauss):
        if gauss=='Reduced':
            s=1/np.sqrt(3); return np.array([[-s,-s],[s,-s],[s,s],[-s,s]]),np.ones(4)
        pts=np.array([
            [-0.7745966692,-.7745966692],[0.7745966692,-.7745966692],
            [0.7745966692,0.7745966692],[-0.7745966692,0.7745966692],
            [0.,-.7745966692],[0.7745966692,0.],[0.,0.7745966692],[-0.7745966692,0.],[0.,0.]])
        wts=np.array([0.308641975641025]*4+[0.493827160493827]*4+[0.790123456790123])
        return pts,wts
    def _BdetJ(self,nodes,xi,eta):
        dxi=self.dshape_dxi(xi,eta); deta=self.dshape_deta(xi,eta)
        J=np.zeros((2,2))
        for i in range(8):
            J[0,0]+=dxi[i]*nodes[i,0]; J[0,1]+=dxi[i]*nodes[i,1]
            J[1,0]+=deta[i]*nodes[i,0]; J[1,1]+=deta[i]*nodes[i,1]
        detJ=np.linalg.det(J); invJ=np.linalg.inv(J)
        B=np.zeros((3,16))
        for i in range(8):
            dx=invJ[0,0]*dxi[i]+invJ[0,1]*deta[i]; dy=invJ[1,0]*dxi[i]+invJ[1,1]*deta[i]
            B[0,2*i]=dx; B[1,2*i+1]=dy; B[2,2*i]=dy; B[2,2*i+1]=dx
        return B, detJ
    def Ke(self,nodes,D,t,gauss):
        gp,gw=self.gauss_quadrature(gauss); K=np.zeros((16,16))
        for (xi,eta),w in zip(gp,gw):
            B,dJ=self._BdetJ(nodes,xi,eta); K+=w*t*(B.T@D@B)*abs(dJ)
        return K
    def B_matrix(self,nodes,xi,eta): return self._BdetJ(nodes,xi,eta)
    def shape_functions(self, xi, eta):
        return np.array([
            -0.25*(1-xi)*(1-eta)*(1+xi+eta),
            -0.25*(1+xi)*(1-eta)*(1-xi+eta),
            -0.25*(1+xi)*(1+eta)*(1-xi-eta),
            -0.25*(1-xi)*(1+eta)*(1+xi-eta),
            0.5*(1-xi**2)*(1-eta), 0.5*(1+xi)*(1-eta**2),
            0.5*(1-xi**2)*(1+eta), 0.5*(1-xi)*(1-eta**2)])
    def stress_at(self,nodes,D,u,xi,eta):
        B,_=self._BdetJ(nodes,xi,eta); return D@(B@u)


# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
#  1D Element classes — from core.py, adapted for the unified solver
# ══════════════════════════════════════════════════════════════════════════════

def _elem_length(c1, c2):
    return math.hypot(c2[0]-c1[0], c2[1]-c1[1])

def _elem_cs(c1, c2):
    L = _elem_length(c1, c2)
    return (c2[0]-c1[0])/L, (c2[1]-c1[1])/L   # cosine, sine


class TrussLinear1D:
    """2-node 2-DOF-per-node truss element (axial only)."""
    dofs_per_node = 2

    @staticmethod
    def rotation_matrix(c, s):
        return np.array([[c, s, 0, 0],
                         [0, 0, c, s]])

    @staticmethod
    def local_stiffness(area, L, E):
        k = E * area / L
        return np.array([[ k, -k],
                          [-k,  k]])

    def Ke(self, coords, E, area, **_kw):
        c1, c2 = coords[0], coords[1]
        L = _elem_length(c1, c2); c, s = _elem_cs(c1, c2)
        R = self.rotation_matrix(c, s)
        Kl = self.local_stiffness(area, L, E)
        return R.T @ Kl @ R    # 4×4 in global [ux1,uy1,ux2,uy2]


class BeamLinear1D:
    """2-node 3-DOF-per-node Euler-Bernoulli or Timoshenko beam element."""
    dofs_per_node = 3

    @staticmethod
    def rotation_matrix(c, s):
        return np.array([[c,  s, 0, 0,  0, 0],
                         [-s, c, 0, 0,  0, 0],
                         [0,  0, 1, 0,  0, 0],
                         [0,  0, 0, c,  s, 0],
                         [0,  0, 0, -s, c, 0],
                         [0,  0, 0, 0,  0, 1]])

    @staticmethod
    def _section(span_y, span_z, sec_type):
        if sec_type == 'Ellipse':
            A = math.pi * span_y * span_z
            I = (math.pi / 4) * span_z * span_y**3
        else:  # Rectangular
            A = span_y * span_z
            I = span_y**3 * span_z / 12
        return A, I

    @staticmethod
    def _shear_factor(nu, span_y, span_z, sec_type):
        if sec_type == 'Ellipse':
            return (12*(1+nu)*span_y**2*(3*span_y**2+span_z**2)) / \
                   ((40+37*nu)*span_y**4 + (16+10*nu)*span_y**2*span_z**2 + nu*span_z**4)
        else:  # Rectangular
            return (10*(1+nu)) / (12+11*nu)

    def local_stiffness(self, A, I, L, E, nu, theory, span_y, span_z, sec_type):
        if theory == 'Euler-Bernoulli':
            g = I * E / L**3; k = E * A / L
            return np.array([
                [ k,       0,          0,         -k,       0,          0      ],
                [ 0,  12*g,      6*L*g,         0,  -12*g,      6*L*g  ],
                [ 0,   6*L*g,  4*L**2*g,        0,   -6*L*g,  2*L**2*g ],
                [-k,       0,          0,          k,       0,          0      ],
                [ 0, -12*g,     -6*L*g,         0,   12*g,     -6*L*g  ],
                [ 0,   6*L*g,  2*L**2*g,        0,   -6*L*g,  4*L**2*g ],
            ])
        else:  # Timoshenko
            G  = E / (2*(1+nu))
            ks = self._shear_factor(nu, span_y, span_z, sec_type)
            k  = E * A / L
            ksg = ks * A * G
            EI  = I * E
            return np.array([
                [ k,        0,             -k,       0,            0           ],
                [ 0,  ksg/L,    ksg/2,     0, -ksg/L,   ksg/2      ],
                [ 0,  ksg/2,   EI/L+ksg*L/4, 0, -ksg/2, -EI/L+ksg*L/4 ],
                [-k,       0,              k,       0,            0           ],
                [ 0, -ksg/L,   -ksg/2,    0,  ksg/L,  -ksg/2      ],
                [ 0,  ksg/2,  -EI/L+ksg*L/4, 0, -ksg/2, EI/L+ksg*L/4 ],
            ])

    def Ke(self, coords, E, nu, span_y, span_z, sec_type, theory, **_kw):
        c1, c2 = coords[0], coords[1]
        L = _elem_length(c1, c2); c, s = _elem_cs(c1, c2)
        R = self.rotation_matrix(c, s)
        A, I = self._section(span_y, span_z, sec_type)
        Kl = self.local_stiffness(A, I, L, E, nu, theory, span_y, span_z, sec_type)
        return R.T @ Kl @ R   # 6×6

    def Ke_AI(self, coords, E, nu, A, I, theory, **_kw):
        """Variant of Ke that takes A and I directly (from Element Settings).
        For Timoshenko, uses κ = 5/6 (general-section shear correction factor)."""
        c1, c2 = coords[0], coords[1]
        L = _elem_length(c1, c2); c, s = _elem_cs(c1, c2)
        R = self.rotation_matrix(c, s)
        if theory == 'Euler-Bernoulli':
            Kl = self._ke_euler(A, I, L, E)
        else:  # Timoshenko — κ = 5/6 default
            Kl = self._ke_timoshenko_kappa(A, I, L, E, nu, kappa=5.0/6.0)
        return R.T @ Kl @ R

    @staticmethod
    def _ke_euler(A, I, L, E):
        g = I * E / L**3; k = E * A / L
        return np.array([
            [ k,       0,          0,         -k,       0,          0      ],
            [ 0,  12*g,      6*L*g,         0,  -12*g,      6*L*g  ],
            [ 0,   6*L*g,  4*L**2*g,        0,   -6*L*g,  2*L**2*g ],
            [-k,       0,          0,          k,       0,          0      ],
            [ 0, -12*g,     -6*L*g,         0,   12*g,     -6*L*g  ],
            [ 0,   6*L*g,  2*L**2*g,        0,   -6*L*g,  4*L**2*g ],
        ])

    @staticmethod
    def _ke_timoshenko_kappa(A, I, L, E, nu, kappa):
        G   = E / (2*(1+nu))
        k   = E * A / L
        ksg = kappa * A * G
        EI  = I * E
        return np.array([
            [ k,        0,                0,         -k,       0,               0           ],
            [ 0,  ksg/L,    ksg/2,         0, -ksg/L,   ksg/2               ],
            [ 0,  ksg/2,   EI/L+ksg*L/4,  0, -ksg/2, -EI/L+ksg*L/4         ],
            [-k,       0,                0,          k,       0,               0           ],
            [ 0, -ksg/L,   -ksg/2,        0,  ksg/L,  -ksg/2               ],
            [ 0,  ksg/2,  -EI/L+ksg*L/4,  0, -ksg/2, EI/L+ksg*L/4          ],
        ])


class BeamQuadratic1D:
    """3-node quadratic beam element (9 DOFs: [ux,uy,rz] × 3 nodes).

    Node ordering: node 0 = end1, node 1 = end2, node 2 = mid-point.
    Shape functions from post.py Quadratic beam_shape_functions.
    Euler-Bernoulli: full Gauss integration (5-point).
    Timoshenko: full Gauss for bending/axial, reduced (2-point) for shear
                to avoid shear locking.
    """
    dofs_per_node = 3

    @staticmethod
    def rotation_matrix(c, s):
        """9×9 block-diagonal rotation matrix for 3 nodes."""
        T3 = np.array([[c,  s, 0],
                       [-s, c, 0],
                       [0,  0, 1]])
        R = np.zeros((9, 9))
        R[0:3, 0:3] = T3
        R[3:6, 3:6] = T3
        R[6:9, 6:9] = T3
        return R

    @staticmethod
    def _beam_shape(x, L):
        """Quadratic beam shape functions at position x ∈ [0, L].
        Returns N[9]: axial (0,3,6), transverse (1,4,7), rotation (2,5,8)
        for nodes 0 (end1), 1 (end2), 2 (mid)."""
        N1 = 2*x**2/L**2 - 3*x/L + 1
        N2 = 66*x**3/L**3 - 23*x**2/L**2 - 68*x**4/L**4 + 24*x**5/L**5 + 1
        N3 = x - 6*x**2/L + 13*x**3/L**2 - 12*x**4/L**3 + 4*x**5/L**4
        N4 = 2*x**2/L**2 - x/L
        N5 = 7*x**2/L**2 - 34*x**3/L**3 + 52*x**4/L**4 - 24*x**5/L**5
        N6 = 5*x**3/L**2 - x**2/L - 8*x**4/L**3 + 4*x**5/L**4
        N7 = 4*x/L - 4*x**2/L**2
        N8 = 16*x**2/L**2 - 32*x**3/L**3 + 16*x**4/L**4
        N9 = 32*x**3/L**2 - 8*x**2/L - 40*x**4/L**3 + 16*x**5/L**4
        return np.array([N1, N2, N3, N4, N5, N6, N7, N8, N9])

    @staticmethod
    def _beam_shape_d2(x, L):
        """Second derivative (curvature) of transverse shape functions."""
        d2N2 = 2*(-23*L**3 + 198*L**2*x - 408*L*x**2 + 240*x**3)/L**5
        d2N3 = 2*(-6*L**3 + 39*L**2*x - 72*L*x**2 + 40*x**3)/L**4
        d2N5 = 2*(7*L**3 - 102*L**2*x + 312*L*x**2 - 240*x**3)/L**5
        d2N6 = 2*(-L**3 + 15*L**2*x - 48*L*x**2 + 40*x**3)/L**4
        d2N8 = 32*(L**2 - 6*L*x + 6*x**2)/L**4
        d2N9 = 16*(-L**3 + 12*L**2*x - 30*L*x**2 + 20*x**3)/L**4
        return np.array([d2N2, d2N3, d2N5, d2N6, d2N8, d2N9])

    @staticmethod
    def _beam_shape_d1_axial(x, L):
        """First derivatives of axial shape functions."""
        dN1 = (-3*L + 4*x)/L**2
        dN4 = (-L + 4*x)/L**2
        dN7 = 4*(L - 2*x)/L**2
        return np.array([dN1, dN4, dN7])

    @staticmethod
    def _beam_shape_d1_trans(x, L):
        """First derivatives of transverse shape functions."""
        dN2 = 2*x*(-23*L**3 + 99*L**2*x - 136*L*x**2 + 60*x**3)/L**5
        dN3 = 1 - 12*x/L + 39*x**2/L**2 - 48*x**3/L**3 + 20*x**4/L**4
        dN5 = 2*x*(7*L**3 - 51*L**2*x + 104*L*x**2 - 60*x**3)/L**5
        dN6 = x*(-2*L**3 + 15*L**2*x - 32*L*x**2 + 20*x**3)/L**4
        dN8 = 32*x*(L**2 - 3*L*x + 2*x**2)/L**4
        dN9 = 16*x*(-L**3 + 6*L**2*x - 10*L*x**2 + 5*x**3)/L**4
        return np.array([dN2, dN3, dN5, dN6, dN8, dN9])

    def _local_Ke_euler_bernoulli(self, A, I, L, E):
        """9×9 local stiffness — Euler-Bernoulli (5-point Gauss)."""
        # 5-point Gauss on [0, L]
        xi5 = np.array([0.046910077, 0.230765346, 0.5,
                        0.769234654, 0.953089923]) * L
        w5  = np.array([0.118463443, 0.239314335, 0.284444444,
                        0.239314335, 0.118463443]) * L
        K = np.zeros((9, 9))
        for x, w in zip(xi5, w5):
            # Axial: N_u = [N1, N4, N7] at DOFs [0,3,6]
            dNu = self._beam_shape_d1_axial(x, L)   # shape (3,)
            # Bending: N_v = [N2,N3,N5,N6,N8,N9] at DOFs [1,2,4,5,7,8]
            d2Nv = self._beam_shape_d2(x, L)         # shape (6,)
            # Axial DOF indices in 9-DOF system: 0,3,6
            u_dofs = [0, 3, 6]
            # Bending DOF indices: 1,2,4,5,7,8
            v_dofs = [1, 2, 4, 5, 7, 8]
            # Axial contribution
            for a, ia in enumerate(u_dofs):
                for b, ib in enumerate(u_dofs):
                    K[ia, ib] += w * E * A * dNu[a] * dNu[b]
            # Bending contribution
            for a, ia in enumerate(v_dofs):
                for b, ib in enumerate(v_dofs):
                    K[ia, ib] += w * E * I * d2Nv[a] * d2Nv[b]
        return K

    def _local_Ke_timoshenko(self, A, I, L, E, nu, kappa=5.0/6.0):
        """9×9 local stiffness — Timoshenko, closed-form (no quadrature).

        Ported directly from the reference implementation (core.py,
        BeamQuadratic.calculate_local_stiffness_matrix). DOF order
        [u0,v0,θ0, u1,v1,θ1, um,vm,θm] matches this class's convention
        exactly. Verified against rigid-body patch tests (pure translation
        and pure rigid rotation both give ~0 strain energy, vs. ~1e9 for
        an earlier quadrature-based attempt that used the wrong shape
        functions for θ — see git history / prior discussion).

        `kappa` here plays the role of core.py's section-dependent shear
        correction factor `ks`; this call site only has A and I (not the
        section span/shape), so it uses the same fixed κ=5/6 fallback the
        2-node BeamElement1D.Ke_AI/_ke_timoshenko_kappa already uses in
        the identical situation. If span_y/span_z/section_type become
        available here too, swap in the same `_shear_factor` formula used
        there for consistency.
        """
        G  = E / (2 * (1 + nu))
        ks = kappa
        k  = (E * A) / (3 * L)
        AGks = A * G * ks
        return np.array([
            [7*k, 0, 0, k, 0, 0, -8*k, 0, 0],
            [0, 7*AGks/(3*L), AGks/2, 0, AGks/(3*L), -AGks/6, 0, -8*AGks/(3*L), 2*AGks/3],
            [0, AGks/2, (2*AGks*L**2 + 35*E*I)/(15*L), 0, AGks/6, -(AGks*L**2 - 10*E*I)/(30*L), 0, -2*AGks/3, (AGks*L**2 - 40*E*I)/(15*L)],
            [k, 0, 0, 7*k, 0, 0, -8*k, 0, 0],
            [0, AGks/(3*L), AGks/6, 0, 7*AGks/(3*L), -AGks/2, 0, -8*AGks/(3*L), -2*AGks/3],
            [0, -AGks/6, -(AGks*L**2 - 10*E*I)/(30*L), 0, -AGks/2, (2*AGks*L**2 + 35*E*I)/(15*L), 0, 2*AGks/3, (AGks*L**2 - 40*E*I)/(15*L)],
            [-8*k, 0, 0, -8*k, 0, 0, 16*k, 0, 0],
            [0, -8*AGks/(3*L), -2*AGks/3, 0, -8*AGks/(3*L), 2*AGks/3, 0, 16*AGks/(3*L), 0],
            [0, 2*AGks/3, (AGks*L**2 - 40*E*I)/(15*L), 0, -2*AGks/3, (AGks*L**2 - 40*E*I)/(15*L), 0, 0, (8*AGks*L**2 + 80*E*I)/(15*L)],
        ])

    def Ke_AI(self, coords, E, nu, A, I, theory, **_kw):
        """9×9 global stiffness matrix.
        coords: shape (3,2) — [end1, end2, mid] coordinates."""
        c1, c2 = coords[0], coords[1]
        L = _elem_length(c1, c2)
        c, s = _elem_cs(c1, c2)
        R = self.rotation_matrix(c, s)
        if theory == 'Euler-Bernoulli':
            Kl = self._local_Ke_euler_bernoulli(A, I, L, E)
        else:
            Kl = self._local_Ke_timoshenko(A, I, L, E, nu)
        return R.T @ Kl @ R


def _eval_expr_si(expr: str, unit: str) -> Optional[float]:
    """Evaluate a parameter expression and convert to SI via unit multiplier."""
    try:
        from .app_globals import _eval_param
        from .data_model import UNIT_LOOKUP
        raw = _eval_param(expr)
        if raw is None: return None
        _, mult = UNIT_LOOKUP.get(unit, ("", 1.0))
        return raw * mult
    except Exception:
        return None


def _D(E, nu, planar_state):
    if planar_state=='Plane Stress':
        return (E/(1-nu**2))*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    return (E/((1+nu)*(1-2*nu)))*np.array([[1-nu,nu,0],[nu,1-nu,0],[0,0,(1-2*nu)/2]])


def _alpha_inplane(alpha, nu, planar_state):
    """Effective in-plane thermal expansion coefficient of the 2-D model.

    Plane stress (sigma_z = 0): the free out-of-plane strain does not enter the
    in-plane law, so the eigenstrain is  eps_th = alpha*dT*[1,1,0].
    Plane strain (eps_z = 0 in total): the constrained thermal expansion
    alpha*dT in z produces sigma_z = -E*alpha*dT + nu*(sx+sy), which feeds back
    into the in-plane strains through Poisson's ratio. Eliminating eps_z gives
    the corrected in-plane eigenstrain  eps_th = (1+nu)*alpha*dT*[1,1,0]
    together with the plane-strain matrix D.
    """
    return alpha * (1.0 + nu) if planar_state == 'Plane Strain' else alpha


def _sigma_z(E, nu, alpha, dT, sx, sy, planar_state):
    """Out-of-plane normal stress of the 2-D model (needed for von Mises,
    Tresca and the principal stresses).

    Plane stress: 0.  Plane strain (eps_z = 0): sigma_z = nu*(sx+sy) - E*alpha*dT,
    where the second term is the thermal part (zero without a thermal load).
    """
    if planar_state == 'Plane Strain':
        return nu * (sx + sy) - (E * alpha * dT if alpha is not None else 0.0)
    return 0.0


def _extrap_matrix(is_quad: bool, eorder: int, gauss: str) -> np.ndarray:
    """
    Extrapolation matrix E  (n_nodes × n_gauss_pts) matching post.py exactly.
    Multiplied as:  nodal_vals = E @ gauss_pt_vals
    For T3/T6/Q4/Q8 with Enhanced or Reduced integration.
    """
    if not is_quad:
        if eorder == 1:   # T3
            if gauss == 'Reduced':
                return np.ones((3, 1))          # 1 Gauss pt → 3 nodes (constant)
            else:                               # Enhanced: 3 Gauss pts → 3 nodes
                return np.array([[5/3, -1/3, -1/3],
                                 [-1/3, 5/3, -1/3],
                                 [-1/3, -1/3, 5/3]])
        else:             # T6
            if gauss == 'Reduced':              # 3 Gauss pts → 6 nodes
                return np.array([[5/3, -1/3, -1/3],
                                 [-1/3, 5/3, -1/3],
                                 [-1/3, -1/3, 5/3],
                                 [4/3,  4/3, -5/3],
                                 [-5/3, 4/3,  4/3],
                                 [4/3, -5/3,  4/3]])
            else:                               # Enhanced: 4 Gauss pts → 6 nodes
                return np.array([
                    [2.097345281304317,   0.2663977795893295, 0.2663977795893295,
                     -0.7663977793862496, -0.09734528171047671, -0.7663977793862498],
                    [0.2663977798523436,  2.097345281933521,  0.2663977796459928,
                     -0.7663977801429132, -0.7663977795492636, -0.09734528173968039],
                    [0.2663977798523436,  0.2663977796459928, 2.097345281933521,
                     -0.09734528173968042, -0.7663977795492636, -0.7663977801429132],
                    [0.06659944471738148, 0.06659944490047626, 0.1247396509565921,
                     1.12526034861002, -0.1915994446256876, -0.1915994445587823],
                    [0.1247396511912746,  0.06659944492880787, 0.06659944492880789,
                     -0.1915994449371139, 1.125260348825338, -0.191599444937114],
                    [0.06659944471738147, 0.1247396509565921, 0.06659944490047626,
                     -0.1915994445587823, -0.1915994446256875, 1.12526034861002],
                ]).T   # post.py shape is (6×6) with cols=gauss; transpose → (6×4) for 4-pt case
                # NOTE: post.py's T6 Enhanced E is 6×6 (cols = local nodes evaluated for extrap)
                # We use a direct (6 nodes × 4 gauss pts) matrix derived from the same source
    else:
        if eorder == 1:   # Q4
            if gauss == 'Reduced':
                return np.ones((4, 1))          # 1 Gauss pt → 4 nodes (constant)
            else:                               # Enhanced: 4 Gauss pts → 4 nodes
                s3 = np.sqrt(3)
                return np.array([
                    [1+s3/2, -0.5, 1-s3/2, -0.5],
                    [-0.5, 1+s3/2, -0.5, 1-s3/2],
                    [1-s3/2, -0.5, 1+s3/2, -0.5],
                    [-0.5, 1-s3/2, -0.5, 1+s3/2],
                ])
        else:             # Q8
            if gauss == 'Reduced':              # 4 Gauss pts → 8 nodes
                s3 = np.sqrt(3)
                return np.array([
                    [1+s3/2, -0.5, 1-s3/2, -0.5],
                    [-0.5, 1+s3/2, -0.5, 1-s3/2],
                    [1-s3/2, -0.5, 1+s3/2, -0.5],
                    [-0.5, 1-s3/2, -0.5, 1+s3/2],
                    [0.25*(1+s3), 0.25*(1+s3), 0.25*(1-s3), 0.25*(1-s3)],
                    [0.25*(1-s3), 0.25*(1+s3), 0.25*(1+s3), 0.25*(1-s3)],
                    [0.25*(1-s3), 0.25*(1-s3), 0.25*(1+s3), 0.25*(1+s3)],
                    [0.25*(1+s3), 0.25*(1-s3), 0.25*(1-s3), 0.25*(1+s3)],
                ])
            else:                               # Enhanced: 9 Gauss pts → 8 nodes
                s15 = np.sqrt(15); s108 = np.sqrt(125/108)
                return np.array([
                    [1+s108, 1/6, 1-s108, 1/6,
                     (-3-s15)/9, (-3+s15)/9, (-3+s15)/9, (-3-s15)/9],
                    [1/6, 1+s108, 1/6, 1-s108,
                     (-3-s15)/9, (-3-s15)/9, (-3+s15)/9, (-3+s15)/9],
                    [1-s108, 1/6, 1+s108, 1/6,
                     (-3+s15)/9, (-3-s15)/9, (-3-s15)/9, (-3+s15)/9],
                    [1/6, 1-s108, 1/6, 1+s108,
                     (-3+s15)/9, (-3+s15)/9, (-3-s15)/9, (-3-s15)/9],
                    [1/6, 1/6, 1/6, 1/6,
                     (3+s15)/6, -1/3, (3-s15)/6, -1/3],
                    [1/6, 1/6, 1/6, 1/6,
                     -1/3, (3+s15)/6, -1/3, (3-s15)/6],
                    [1/6, 1/6, 1/6, 1/6,
                     (3-s15)/6, -1/3, (3+s15)/6, -1/3],
                    [1/6, 1/6, 1/6, 1/6,
                     -1/3, (3-s15)/6, -1/3, (3+s15)/6],
                ])


# ══════════════════════════════════════════════════════════════════════════════
#  Sparse partition-and-solve  (identical to core.py solve() logic)
# ══════════════════════════════════════════════════════════════════════════════

def _sparse_solve(K_csc, U_obj, P):
    """
    U_obj: object array, U_obj[i]=float if prescribed, None if free.
    Returns (U_full, F_full, known_mask, success, method_str).
    known_mask is a boolean array — True where a DOF was prescribed;
    F_full[known_mask] are the reaction forces at those DOFs.
    """
    try:
        known   = np.array([u is not None for u in U_obj], dtype=bool)
        unknown = ~known
        U_k = np.array([float(u) for u in U_obj[known]], dtype=float)
        P_k = P[unknown].astype(float)

        KAA = K_csc[unknown,:][:,unknown].tocsc()
        KAB = K_csc[unknown,:][:,known]
        KBA = K_csc[known,  :][:,unknown]
        KBB = K_csc[known,  :][:,known]

        rhs = P_k - KAB.dot(U_k)

        cond = None
        try:
            cond = np.linalg.cond(KAA.toarray())
        except Exception:
            pass

        if cond is not None and cond < 1/sys.float_info.epsilon:
            try:
                lu = splu(KAA); U_uk = lu.solve(rhs); meth = "Sparse LU (SuperLU)"
            except Exception:
                U_uk = spsolve(KAA, rhs); meth = "spsolve"
        else:
            U_uk = np.linalg.lstsq(KAA.toarray(), rhs, rcond=None)[0]
            meth = "lstsq (Moore-Penrose pseudoinverse)"

        F_react = KBA.dot(U_uk) + KBB.dot(U_k)

        U_full = np.empty(len(U_obj), dtype=float)
        U_full[known]   = U_k
        U_full[unknown] = U_uk

        F_full = np.zeros(len(U_obj), dtype=float)
        F_full[known]   = np.asarray(F_react).ravel()
        F_full[unknown] = P_k

        return U_full, F_full, known, True, meth
    except Exception as e:
        traceback.print_exc()
        return None, None, None, False, str(e)


# ══════════════════════════════════════════════════════════════════════════════
#  Reaction-force extraction helper
# ══════════════════════════════════════════════════════════════════════════════

# ──────────────────────────────────────────────────────────────────────────────
#  Sparse helpers shared by the transient solvers
# ──────────────────────────────────────────────────────────────────────────────
def _sparse_lu(A):
    """Factorise the square sparse matrix `A` once and return `solve(rhs) -> x`.

    SuperLU (scipy.sparse.linalg.splu: COLAMD column ordering, partial pivoting)
    does the work.  If SuperLU declares the matrix exactly singular the call falls
    back to dense LAPACK LU, so a degenerate model behaves as it did with dense
    storage (no exception is raised here)."""
    A = csc_matrix(A)
    try:
        return splu(A).solve
    except RuntimeError:
        from scipy.linalg import lu_factor, lu_solve
        dense_lu = lu_factor(A.toarray())
        return lambda rhs: lu_solve(dense_lu, rhs)


def _scatter(rows, cols, vals, dof_ids, Ae):
    """Append element matrix `Ae` (global indices `dof_ids`) to the triplet lists of a
    global sparse matrix.  Entries that several elements contribute to the same
    (row, col) are summed when the triplets are converted by _to_csr()."""
    d = np.asarray(dof_ids, dtype=np.int64)
    n = len(d)
    rows.append(np.repeat(d, n))
    cols.append(np.tile(d, n))
    vals.append(np.asarray(Ae, dtype=float).ravel())


def _to_csr(rows, cols, vals, n):
    """Triplet lists -> n x n CSR matrix (duplicates summed)."""
    if not rows:
        return csr_matrix((n, n))
    return coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()


def _sub(A, r, c):
    """Sub-block A[r, c] of a CSR matrix for index arrays r and c (an empty block
    stays sparse, with the right shape)."""
    if len(r) == 0 or len(c) == 0:
        return csr_matrix((len(r), len(c)))
    return A[r][:, c]


def _extract_reactions(F_full, known_mask, nid2idx, node_ids,
                       study, named_sel_store,
                       dofs_per_node: int = 2) -> Tuple[dict, dict]:
    """Build reaction_forces and reaction_totals from a completed solve.

    F_full[known_mask] are the reaction forces at prescribed DOFs;
    entries at free DOFs are the applied external loads (unused here).

    Returns
    -------
    reaction_forces : {node_index: tuple}  e.g. (Rx, Ry) or (Rx, Ry, Mz)
    reaction_totals : {ns_id: {'Rx': float, 'Ry': float, 'Mz': float}}
    """
    dpn = dofs_per_node
    reaction_forces: Dict[int, tuple] = {}
    reaction_totals: Dict[int, dict]  = {}

    N = len(node_ids)
    for ni in range(N):
        base = dpn * ni
        has_reaction = any((base + d) < len(known_mask) and known_mask[base + d]
                           for d in range(dpn))
        if not has_reaction:
            continue
        components = tuple(
            float(F_full[base + d]) if (base + d) < len(known_mask) and known_mask[base + d] else 0.0
            for d in range(dpn))
        reaction_forces[ni] = components

    if study is None or named_sel_store is None:
        return reaction_forces, reaction_totals

    for bc in getattr(study, 'bcs', []):
        if bc.get('kind') != 'disp':
            continue
        ns_id = bc.get('ns_id')
        if ns_id is None:
            continue
        totals = {'Rx': 0.0, 'Ry': 0.0, 'Mz': 0.0}
        for ni in range(N):
            if ni not in reaction_forces:
                continue
            base = dpn * ni
            comps = reaction_forces[ni]
            if bc.get('fix_x') and known_mask[base]:
                totals['Rx'] += comps[0]
            if bc.get('fix_y') and known_mask[base + 1]:
                totals['Ry'] += comps[1]
            if dpn == 3 and bc.get('fix_z') and known_mask[base + 2]:
                totals['Mz'] += comps[2]
        if ns_id in reaction_totals:
            for k in totals:
                reaction_totals[ns_id][k] += totals[k]
        else:
            reaction_totals[ns_id] = totals

    return reaction_forces, reaction_totals


def _reaction_summary_lines(reaction_totals, named_sel_store) -> List[str]:
    """Format reaction_totals as human-readable lines for the solve message."""
    lines = []
    for ns_id, totals in reaction_totals.items():
        ns = named_sel_store.get(ns_id) if named_sel_store else None
        label = ns.name if ns else f"NS#{ns_id}"
        rx, ry, mz = totals['Rx'], totals['Ry'], totals['Mz']
        line = f"  Reaction @ '{label}':  Rx={rx:+.6g} N  Ry={ry:+.6g} N"
        if abs(mz) > 1e-30:
            line += f"  Mz={mz:+.6g} N·m"
        lines.append(line)
    return lines


# ══════════════════════════════════════════════════════════════════════════════
#  Result container
# ══════════════════════════════════════════════════════════════════════════════

# Result fields that have NO defined value for beam elements. They are stored
# as NaN (never 0.0) so postprocessing can distinguish "undefined" from "zero".
BEAM_UNDEFINED_NODE_ATTRS = (
    "node_vmises", "node_sxx", "node_syy", "node_sxy", "node_tresca",
    "node_s1", "node_s2", "node_s3", "node_exx", "node_eyy", "node_exy")
BEAM_UNDEFINED_ELEM_ATTRS = (
    "elem_vmises", "elem_sxx", "elem_syy", "elem_sxy", "elem_tresca",
    "elem_s1", "elem_s2", "elem_s3", "elem_exx", "elem_eyy", "elem_exy")


class SolverResult:
    def __init__(self):
        self.success     = False
        self.message     = ""
        self.method      = ""
        self.node_ids:   List[int] = []
        self.U           = np.zeros(0)
        self.ux          = np.zeros(0)
        self.uy          = np.zeros(0)
        self.u_mag       = np.zeros(0)
        self.F           = np.zeros(0)
        self.elem_vmises = np.zeros(0)
        self.elem_sxx    = np.zeros(0)
        self.elem_syy    = np.zeros(0)
        self.elem_sxy    = np.zeros(0)
        self.node_vmises = np.zeros(0)
        self.node_sxx    = np.zeros(0)
        self.node_syy    = np.zeros(0)
        self.node_sxy    = np.zeros(0)
        # Strains (nodal-averaged, engineering notation: exy = γxy/2)
        self.node_exx    = np.zeros(0)
        self.node_eyy    = np.zeros(0)
        self.node_exy    = np.zeros(0)   # engineering shear strain γxy
        # Principal stresses (sorted σ1 ≥ σ2 ≥ σ3, 3-D with out-of-plane σz)
        self.node_s1     = np.zeros(0)
        self.node_s2     = np.zeros(0)
        self.node_s3     = np.zeros(0)
        # Tresca stress = max(|σ1-σ2|, |σ2-σ3|, |σ3-σ1|)
        self.node_tresca = np.zeros(0)
        # Element-mean counterparts
        self.elem_exx    = np.zeros(0)
        self.elem_eyy    = np.zeros(0)
        self.elem_exy    = np.zeros(0)
        self.elem_s1     = np.zeros(0)
        self.elem_s2     = np.zeros(0)
        self.elem_s3     = np.zeros(0)
        self.elem_tresca = np.zeros(0)
        self.node_coords: Optional[np.ndarray] = None  # (N,2) original coords
        self.ur: Optional[np.ndarray] = None             # rotations (beam, 3-DOF)
        # Per-element per-local-node stress (list[np.ndarray], one entry per element).
        # elem_nodal_vmises[ei] has shape (nn_local,) — per-element nodal values after
        # applying the extrapolation matrix, before cross-element averaging.
        # Used by the no-averaging contour renderer (smooth within element,
        # discontinuous at boundaries — post.py "Off" behaviour).
        self.elem_nodal_vmises:  list = []
        self.elem_nodal_sxx:     list = []
        self.elem_nodal_syy:     list = []
        self.elem_nodal_sxy:     list = []
        self.elem_nodal_exx:     list = []
        self.elem_nodal_eyy:     list = []
        self.elem_nodal_exy:     list = []
        self.elem_nodal_tresca:  list = []
        self.elem_nodal_s1:      list = []
        self.elem_nodal_s2:      list = []
        self.elem_nodal_s3:      list = []
        # Per-element integration scheme used during solve ('Enhanced' | 'Reduced').
        # Needed by postproc to show the correct Gauss point locations.
        self.elem_gauss_map:    dict = {}   # ei -> 'Enhanced' | 'Reduced'
        # Reaction forces at prescribed DOFs.
        # reaction_forces[node_index] = (Rx, Ry) or (Rx, Ry, Mz) for beam nodes.
        # reaction_totals[ns_id] = {'Rx': float, 'Ry': float, 'Mz': float}
        self.reaction_forces:   dict = {}
        self.reaction_totals:   dict = {}
        # 'beam' | 'truss' | None (None = continuum / unknown). Beam results
        # have NO defined stress/strain in this model (see BEAM_UNDEFINED_*
        # below) — those arrays hold NaN, not zero.
        self.element_family: Optional[str] = None


# ══════════════════════════════════════════════════════════════════════════════
#  Boundary-condition / load assembly
# ══════════════════════════════════════════════════════════════════════════════

def _nodes_in_ns(ns, mesh_nodes: dict) -> List[int]:
    """Return mesh node IDs that have coordinates on the named-selection entities.

    For Physical Points (dim=0): look up nodes whose (x,y) matches the gmsh
    point coordinate.  For Physical Curves (dim=1): return all nodes that lie
    on a boundary element (line element) whose tag is in ns.tags.
    """
    # The mesh already has nodes; named selections carry gmsh entity tags.
    # We use the MeshElement list for dim=1 (boundary edges carry curve tags).
    return []   # overridden below after mesh is available


def _apply_bcs_and_loads(study, ns_store, mesh, nid2idx, N,
                         dofs_per_node: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build U_obj (object array, None=free / float=prescribed) and
    P_vec (load vector) from study.bcs and study.loads.

    dofs_per_node = 2 for continuum/truss, 3 for beam (ux, uy, rz).
    fix_z (Rz) is only applied when dofs_per_node == 3.
    """
    import gmsh

    ndof   = dofs_per_node * N
    U_obj  = np.array([None] * ndof, dtype=object)
    P_vec  = np.zeros(ndof, dtype=float)

    # orig2new: original_gmsh_tag → remapped_0based_id (== key in mesh.nodes and nid2idx)
    orig2new = getattr(mesh, 'orig2new', {})

    def _phys_nodes(ns) -> List[int]:
        """Return remapped mesh node IDs (keys in nid2idx) for physical group ns."""
        # First try using the stored gmsh physical group tag
        if ns.gmsh_tag >= 0:
            try:
                node_tags, _ = gmsh.model.mesh.getNodesForPhysicalGroup(ns.dim, ns.gmsh_tag)[:2]
                # Translate original gmsh node tags → remapped IDs
                result = []
                for t in node_tags:
                    orig = int(t)
                    remapped = orig2new.get(orig, orig)   # fall back to orig if no remap
                    if remapped in nid2idx:
                        result.append(remapped)
                if result:
                    return result
            except Exception as e:
                print(f"[Solver] getNodesForPhysicalGroup({ns.dim}, {ns.gmsh_tag}) failed: {e}")

        # Fallback: query nodes on each entity in ns.tags directly from gmsh
        result = set()
        for etag in ns.tags:
            try:
                node_tags, _ = gmsh.model.mesh.getNodes(ns.dim, etag, includeBoundary=True)[:2]
                for t in node_tags:
                    orig = int(t)
                    remapped = orig2new.get(orig, orig)
                    if remapped in nid2idx:
                        result.add(remapped)
            except Exception:
                pass
        return list(result)

    # ── Displacement BCs ───────────────────────────────────────────────────
    for bc in study.bcs:
        if bc.get('kind') != 'disp': continue
        ns = ns_store.get(bc['ns_id'])
        if ns is None: continue
        nids = _phys_nodes(ns)
        if not nids:
            print(f"[Solver] Warning: displacement BC on '{ns.name}' — no mesh nodes found")

        # Resolve displacement values — new expr+unit format or legacy float
        def _disp_val(expr_key, unit_key, old_key, default=0.0):
            if expr_key in bc:
                from .data_model import UNIT_LOOKUP
                raw = _eval_expr_si(bc[expr_key], bc.get(unit_key, 'm'))
                return raw if raw is not None else default
            return float(bc.get(old_key, default))

        ux_si = _disp_val('ux_expr', 'ux_unit', 'ux', 0.0)
        uy_si = _disp_val('uy_expr', 'uy_unit', 'uy', 0.0)
        rz_si = _disp_val('rz_expr', 'rz_unit', 'rz', 0.0)

        dpn = dofs_per_node
        for nid in nids:
            i = nid2idx[nid]
            if bc.get('fix_x'): U_obj[dpn*i]   = ux_si
            if bc.get('fix_y'): U_obj[dpn*i+1] = uy_si
            # Rz (index 2) only meaningful for beam elements (3 DOF/node)
            if bc.get('fix_z') and dpn == 3:
                U_obj[dpn*i+2] = rz_si

    # ── Loads ──────────────────────────────────────────────────────────────
    for load in study.loads:
        kind = load.get('kind')
        # Cross-study coupling loads (thermal_strain, ...) carry no ns_id —
        # they act on the whole mesh via a resolved parent-study sampler and
        # are assembled separately by the caller. Skip them here rather than
        # indexing load['ns_id'], which would KeyError.
        if kind not in ('force', 'dist_load'):
            continue
        ns = ns_store.get(load.get('ns_id'))
        if ns is None: continue

        # ── Point Force ────────────────────────────────────────────────────
        if kind == 'force':
            nids = _phys_nodes(ns)
            if not nids: continue
            if 'fx_expr' in load:
                fx = _eval_expr_si(load['fx_expr'], load.get('fx_unit','N')) or 0.0
                fy = _eval_expr_si(load['fy_expr'], load.get('fy_unit','N')) or 0.0
                # Point moment Mz (beam only, 3 DOF/node). This was previously
                # read by the transient solver but silently DROPPED here, so a
                # stationary beam study with a point moment solved as if the
                # moment weren't there.
                mz = _eval_expr_si(load.get('mz_expr', '0'),
                                   load.get('mz_unit', 'N·m')) or 0.0
            else:
                fx = float(load.get('fx',0)); fy = float(load.get('fy',0))
                mz = float(load.get('mz',0))
            dpn = dofs_per_node
            for nid in nids:
                i = nid2idx[nid]
                P_vec[dpn*i]   += fx
                P_vec[dpn*i+1] += fy
                if dpn == 3:
                    P_vec[dpn*i+2] += mz

        # ── Distributed Load on Curve ─────────────────────────────────────
        elif kind == 'dist_load':
            _apply_dist_load(load, ns, mesh, nid2idx, P_vec, dofs_per_node)

    return U_obj, P_vec


def _order_edge_segs_by_connectivity(edge_segs):
    """Reorder boundary-edge segments (as collected for a distributed load)
    into geometrically connected chains, instead of trusting whatever order
    the mesh/gmsh API happened to emit them in — for a Named Selection
    spanning several curves that order is essentially curve-tag order, NOT
    the order the curves actually sit in space. This is the order the
    q1→q2 arc-length interpolation in _apply_dist_load walks, so getting it
    right is what makes 'start' and 'end' correspond to real geometry.

    Segments are chained by shared END NODES (na/nb). A segment that must
    be traversed tail-first to continue a chain is flipped in place
    (na<->nb, xa,ya<->xb,yb) so (xa,ya) is always the point nearer the
    chain's start — direction otherwise follows how the curve(s) were
    originally created (e.g. a Line's p1->p2), same as before.

    If the group isn't a single connected path (e.g. two disjoint curves in
    one Named Selection), each connected piece stays internally ordered but
    the pieces are placed in order of their centroid's position along the
    group's own dominant axis, and a warning is logged: arc-length
    interpolation across disconnected curves is inherently ambiguous, so
    this gives a deterministic, inspectable answer, not a guaranteed-correct
    physical one.
    """
    if len(edge_segs) <= 1:
        return list(edge_segs)

    from collections import defaultdict
    at_node = defaultdict(list)
    for i, seg in enumerate(edge_segs):
        at_node[seg[0]].append(i)
        at_node[seg[1]].append(i)

    def flip(seg):
        na, nb, xa, ya, xb, yb, nm = seg
        return (nb, na, xb, yb, xa, ya, nm)

    used = [False] * len(edge_segs)
    chains = []
    for i0 in range(len(edge_segs)):
        if used[i0]:
            continue
        chain = [edge_segs[i0]]
        used[i0] = True

        extended = True
        while extended:
            extended = False
            tail_node = chain[-1][1]
            for j in at_node.get(tail_node, []):
                if used[j]:
                    continue
                na, nb = edge_segs[j][0], edge_segs[j][1]
                if na == tail_node:
                    chain.append(edge_segs[j])
                elif nb == tail_node:
                    chain.append(flip(edge_segs[j]))
                else:
                    continue
                used[j] = True; extended = True; break

        extended = True
        while extended:
            extended = False
            head_node = chain[0][0]
            for j in at_node.get(head_node, []):
                if used[j]:
                    continue
                na, nb = edge_segs[j][0], edge_segs[j][1]
                if nb == head_node:
                    chain.insert(0, edge_segs[j])
                elif na == head_node:
                    chain.insert(0, flip(edge_segs[j]))
                else:
                    continue
                used[j] = True; extended = True; break

        chains.append(chain)

    if len(chains) == 1:
        return chains[0]

    logger.warn(
        f"Distributed load: selected curves form {len(chains)} disconnected "
        f"pieces, not one continuous path — the start/end (q1/q2) direction "
        f"across pieces is a best-effort ordering, not a geometric guarantee. "
        f"Consider applying separate loads per connected curve group instead."
    )
    pts = np.array([[xa, ya] for chain in chains for (_,_,xa,ya,_,_,_) in chain] +
                    [[xb, yb] for chain in chains for (_,_,_,_,xb,yb,_) in chain])
    centre = pts.mean(axis=0)
    pts_c = pts - centre
    cov = pts_c.T @ pts_c
    if np.allclose(cov, 0):
        axis = np.array([1.0, 0.0])
    else:
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis = eigvecs[:, np.argmax(eigvals)]

    def chain_proj(chain):
        cpts = np.array([[xa, ya] for (_,_,xa,ya,_,_,_) in chain])
        c = cpts.mean(axis=0)
        return float((c - centre) @ axis)

    chains.sort(key=chain_proj)
    return [seg for chain in chains for seg in chain]


def _apply_dist_load(load, ns, mesh, nid2idx, P_vec, dofs_per_node: int = 2):
    """
    Apply a linearly-distributed load along a Physical Curve to P_vec.

    Handles both LINEAR (2-node) and QUADRATIC (3-node, mid-side node)
    line/edge elements, and distinguishes THREE physically different
    element families that all happen to show up as 2-DOF/node or
    3-DOF/node "line" mesh elements — each needs its own consistent-load
    formula (references: core.py TrussLinear/TrussQuadratic/BeamLinear/
    BeamQuadratic/TriLinear/TriQuadratic/QuadLinear/QuadQuadratic
    .calculate_global_vectors):

      - TRUSS (2 DOF/node, pin-jointed — no bending resistance at all):
        only the AXIAL component of the given traction does anything
        physically meaningful; the transverse component is discarded
        entirely (not merely rotated — genuinely unused), then the
        resulting scalar axial force is projected onto global (x,y) via
        the beam's own (cosine,sine). Linear: F_a=(L/6)(2q1+q2),
        F_b=(L/6)(2q2+q1). Quadratic: F_end1=(L/6)q1, F_end2=(L/6)q2,
        F_mid=(L/3)(q1+q2) (all axial-scalar, then projected).
      - 2D CONTINUUM BOUNDARY EDGE (2 DOF/node, e.g. Tri6/Quad8 edges):
        general (x,y) traction, no axial/transverse distinction, no
        bending. Linear: F_a=(L/6)(2qa+qb), F_b=(L/6)(2qb+qa).
        Quadratic: F_end1=(L/6)q1, F_end2=(L/6)q2, F_mid=(L/3)(q1+q2).
      - BEAM (3 DOF/node: ux,uy,rz — genuine bending resistance): full
        Hermite-consistent load including equivalent end/mid MOMENTS,
        computed in the beam's local (axial,transverse) frame and
        rotated back to global (moments are frame-invariant under an
        in-plane rotation).

    A TRUSS and a 2D-CONTINUUM edge both have dofs_per_node==2 and both
    show up as "line" mesh elements, so they can't be told apart from a
    single element in isolation — but this app always meshes a model as
    either fully 1D or fully 2D (one dim selector in the Meshing panel),
    so checking whether ANY triangle/quad element exists anywhere in the
    mesh reliably distinguishes the two cases.

    For each boundary edge segment on the curve:
      1. Compute edge length L and beam orientation (cosine,sine).
      2. Interpolate traction at the two END nodes based on arc-length
         parameter t:  q(t) = (1-t)*q_start + t*q_end
      3. Apply the family-appropriate consistent-load formula above.
      4. If csys=='Local': q1/q2 are already given as (tangent, normal)
         components; if 'Global', project as needed per formula.
    Previously, elements with a mid-side node silently dropped it (only
    node_ids[0] and [1] were ever used), so quadratic elements never
    received any share of the load at their mid-node — this is fixed here.
    """
    import gmsh

    csys = load.get('csys', 'Global')
    # Resolve load values — new expr+unit format or legacy float
    def _ld(expr_k, unit_k, old_k, default=0.0):
        if expr_k in load:
            v = _eval_expr_si(load[expr_k], load.get(unit_k, 'N/m'))
            return v if v is not None else default
        return float(load.get(old_k, default))
    q1x = _ld('q1x_expr', 'q1x_unit', 'q1x', 0.0)
    q1y = _ld('q1y_expr', 'q1y_unit', 'q1y', 0.0)
    q2x = _ld('q2x_expr', 'q2x_unit', 'q2x', 0.0)
    q2y = _ld('q2y_expr', 'q2y_unit', 'q2y', 0.0)

    # Is this a Truss mesh (pure 1D, no 2D elements anywhere) or a 2D
    # continuum mesh (whose boundary edges are what we're iterating over)?
    # Only matters when dofs_per_node==2 (Beam meshes are unambiguous).
    is_2d_continuum = any(
        'tri' in str(getattr(e, 'etype', '')).lower() or
        'quad' in str(getattr(e, 'etype', '')).lower()
        for e in mesh.elements
    )

    # Collect boundary edge elements on this curve.
    # edge_segs entries: (nid_a, nid_b, xa, ya, xb, yb, nid_mid_or_None)
    edge_segs = []

    nodes = mesh.nodes  # {nid: MeshNode}
    for elem in mesh.elements:
        # Boundary line elements are stored with etype containing 'line' or 'Bar'
        etype_str = str(getattr(elem, 'etype', '')).lower()
        if 'line' not in etype_str and 'bar' not in etype_str and 'edge' not in etype_str:
            continue
        if getattr(elem, 'physical_tag', None) not in ns.tags and \
           getattr(elem, 'curve_tag', None) not in ns.tags:
            continue
        nn = elem.node_ids
        if len(nn) < 2: continue
        na, nb = int(nn[0]), int(nn[1])
        nm = int(nn[2]) if len(nn) >= 3 else None
        if na not in nid2idx or nb not in nid2idx: continue
        if nm is not None and nm not in nid2idx: nm = None
        xa,ya = nodes[na].coords; xb,yb = nodes[nb].coords
        edge_segs.append((na, nb, xa, ya, xb, yb, nm))

    if not edge_segs:
        # Fallback: use gmsh API to get boundary edges for this physical group
        try:
            import gmsh
            # Get parametric node positions along the curve
            for curve_tag in ns.tags:
                # Get nodes on this curve
                _gnodes = gmsh.model.mesh.getNodes(1, curve_tag, includeBoundary=True)
                node_tags = [int(t) for t in _gnodes[0]]
                coords_arr = np.array(_gnodes[1]).reshape(-1, 3)
                # Sort by parametric coordinate if available, else by x-coord
                if len(_gnodes) > 2 and len(_gnodes[2]) == len(node_tags):
                    params_arr = np.array(_gnodes[2])
                    sort_idx = np.argsort(params_arr)
                else:
                    sort_idx = np.argsort(coords_arr[:, 0])
                node_tags = [node_tags[i] for i in sort_idx]
                coords_arr = coords_arr[sort_idx]
                # Build edge segments (fallback path has no mid-node info)
                orig2new = getattr(mesh, 'orig2new', {})
                for k in range(len(node_tags)-1):
                    na_orig = node_tags[k]; nb_orig = node_tags[k+1]
                    na = orig2new.get(int(na_orig), int(na_orig))
                    nb = orig2new.get(int(nb_orig), int(nb_orig))
                    if na not in nid2idx or nb not in nid2idx: continue
                    xa,ya = coords_arr[k,0], coords_arr[k,1]
                    xb,yb = coords_arr[k+1,0], coords_arr[k+1,1]
                    edge_segs.append((na, nb, xa, ya, xb, yb, None))
        except Exception as e:
            print(f"[Solver] dist_load fallback failed: {e}")
            return

    if not edge_segs:
        print(f"[Solver] Warning: no edge segments found for distributed load on '{ns.name}'")
        return

    # Order segments geometrically (chain by shared endpoints) rather than
    # trusting raw mesh/gmsh iteration order — see docstring above.
    edge_segs = _order_edge_segs_by_connectivity(edge_segs)

    # Total arc length for interpolation parameter
    total_len = sum(math.hypot(xb-xa, yb-ya) for na,nb,xa,ya,xb,yb,nm in edge_segs)
    if total_len < 1e-30: return

    dpn = dofs_per_node
    arc = 0.0
    for na, nb, xa, ya, xb, yb, nm in edge_segs:
        seg_len = math.hypot(xb-xa, yb-ya)
        # Parameter at start and end of this segment
        t1 = arc / total_len
        t2 = (arc + seg_len) / total_len
        arc += seg_len

        # Traction at both end-nodes (linearly interpolated along curve)
        qa = np.array([(1-t1)*q1x + t1*q2x, (1-t1)*q1y + t1*q2y])
        qb = np.array([(1-t2)*q1x + t2*q2x, (1-t2)*q1y + t2*q2y])

        ia = nid2idx[na]; ib = nid2idx[nb]
        cosine = (xb-xa)/seg_len; sine = (yb-ya)/seg_len

        if nm is None:
            # ── LINEAR (2-node) element ──────────────────────────────────
            if dpn == 3:
                # BEAM (Euler-Bernoulli or Timoshenko, 2-node) — full
                # Hermite-consistent load with equivalent end MOMENTS.
                # Reference: core.py BeamLinear.calculate_global_vectors.
                if csys == 'Local':
                    p1x, p1y = qa[0], qa[1]
                    p2x, p2y = qb[0], qb[1]
                else:
                    p1x =  qa[0]*cosine + qa[1]*sine
                    p1y = -qa[0]*sine   + qa[1]*cosine
                    p2x =  qb[0]*cosine + qb[1]*sine
                    p2y = -qb[0]*sine   + qb[1]*cosine
                L = seg_len
                R_local = np.array([
                    (L/6.0)*(2*p1x + p2x),
                    (L/60.0)*(21*p1y + 9*p2y),
                    (L/60.0)*(3*p1y*L + 2*p2y*L),
                    (L/6.0)*(2*p2x + p1x),
                    (L/60.0)*(9*p1y + 21*p2y),
                    (L/60.0)*(-2*p1y*L - 3*p2y*L),
                ])

                def _to_global(fx, fy):
                    return cosine*fx - sine*fy, sine*fx + cosine*fy
                gfx1, gfy1 = _to_global(R_local[0], R_local[1]); gmz1 = R_local[2]
                gfx2, gfy2 = _to_global(R_local[3], R_local[4]); gmz2 = R_local[5]
                P_vec[dpn*ia] += gfx1; P_vec[dpn*ia+1] += gfy1; P_vec[dpn*ia+2] += gmz1
                P_vec[dpn*ib] += gfx2; P_vec[dpn*ib+1] += gfy2; P_vec[dpn*ib+2] += gmz2
            elif is_2d_continuum:
                # 2D continuum boundary edge — general (x,y), no bending.
                # Reference: core.py TriLinear/QuadLinear.
                if csys == 'Local':
                    R = np.array([[cosine, -sine], [sine, cosine]])
                    qa_ = R @ qa; qb_ = R @ qb
                else:
                    qa_, qb_ = qa, qb
                fa = (seg_len/6) * (2*qa_ + qb_)
                fb = (seg_len/6) * (2*qb_ + qa_)
                P_vec[dpn*ia]   += fa[0]; P_vec[dpn*ia+1] += fa[1]
                P_vec[dpn*ib]   += fb[0]; P_vec[dpn*ib+1] += fb[1]
            else:
                # TRUSS — axial-only (pin-jointed, no transverse
                # resistance). Only q1x/q2x are used; q1y/q2y are
                # discarded entirely, matching core.py TrussLinear (which
                # never even reads the y-component pressure fields).
                Fa_local = (seg_len/6.0) * (2*qa[0] + qb[0])
                Fb_local = (seg_len/6.0) * (2*qb[0] + qa[0])
                P_vec[dpn*ia]   += cosine*Fa_local; P_vec[dpn*ia+1] += sine*Fa_local
                P_vec[dpn*ib]   += cosine*Fb_local; P_vec[dpn*ib+1] += sine*Fb_local
            continue

        im = nid2idx[nm]
        L = seg_len   # full element length end1→end2 (mid assumed at L/2)

        if dpn == 2 and is_2d_continuum:
            # ── QUADRATIC 2D continuum edge (Tri6/Quad8 boundary, no
            # bending/rotation DOF) — plain quadratic-Lagrange consistent
            # load. Reference: core.py TriQuadratic/QuadQuadratic
            # calculate_global_vectors pressure formula.
            if csys == 'Local':
                R = np.array([[cosine, -sine], [sine, cosine]])
                qa = R @ qa; qb = R @ qb
            f_end1 = (L/6.0) * qa
            f_end2 = (L/6.0) * qb
            f_mid  = (L/3.0) * (qa + qb)
            P_vec[dpn*ia]   += f_end1[0]; P_vec[dpn*ia+1] += f_end1[1]
            P_vec[dpn*ib]   += f_end2[0]; P_vec[dpn*ib+1] += f_end2[1]
            P_vec[dpn*im]   += f_mid[0];  P_vec[dpn*im+1] += f_mid[1]
        elif dpn == 2:
            # ── TRUSS, quadratic (3 nodes, axial-only). Reference:
            # core.py TrussQuadratic.calculate_global_vectors — only
            # x1_pres/x2_pres are read, y-component is discarded, and the
            # scalar axial consistent load is projected onto (cos,sine).
            Fa_local   = (L/6.0) * qa[0]
            Fb_local   = (L/6.0) * qb[0]
            Fmid_local = (L/3.0) * (qa[0] + qb[0])
            P_vec[dpn*ia] += cosine*Fa_local;   P_vec[dpn*ia+1] += sine*Fa_local
            P_vec[dpn*ib] += cosine*Fb_local;   P_vec[dpn*ib+1] += sine*Fb_local
            P_vec[dpn*im] += cosine*Fmid_local; P_vec[dpn*im+1] += sine*Fmid_local
        else:
            # ── QUADRATIC BEAM (3 nodes, 3 DOF/node: ux,uy,rz) ──────────
            # Reference: core.py BeamQuadratic.calculate_global_vectors.
            # Work in the beam's LOCAL (axial, transverse) frame, apply the
            # Hermite-consistent 9-term load vector (this produces
            # equivalent end/mid moments too, unlike the naive linear
            # formula), then rotate the (Fx,Fy) pairs back to global — the
            # moment (rz) components are frame-invariant under an in-plane
            # rotation, so they're left unchanged.
            cosine = (xb-xa)/L; sine = (yb-ya)/L
            if csys == 'Local':
                # q1/q2 already given as (tangent, normal) = (local x, local y)
                p1x, p1y = qa[0], qa[1]
                p2x, p2y = qb[0], qb[1]
            else:
                # Project global traction onto the beam's local axes
                p1x =  qa[0]*cosine + qa[1]*sine
                p1y = -qa[0]*sine   + qa[1]*cosine
                p2x =  qb[0]*cosine + qb[1]*sine
                p2y = -qb[0]*sine   + qb[1]*cosine

            # Local consistent load vector [Fx1,Fy1,Mz1, Fx2,Fy2,Mz2, Fxm,Fym,Mzm]
            R_local = np.array([
                (L/6.0)*p1x,
                (L/420.0)*(19*p2y + 79*p1y),
                (L**2)*((p2y/210.0) + (p1y/84.0)),

                (L/6.0)*p2x,
                (L/420.0)*(79*p2y + 19*p1y),
                -(L**2)*((p1y/210.0) + (p2y/84.0)),

                (L/3.0)*(p1x + p2x),
                (4*L/15.0)*(p2y + p1y),
                (2*(L**2)/105.0)*(p2y - p1y),
            ])

            # Rotate each node's (Fx,Fy) pair back to global; Mz unchanged.
            def _to_global(fx, fy):
                return cosine*fx - sine*fy, sine*fx + cosine*fy

            gfx1, gfy1 = _to_global(R_local[0], R_local[1]); gmz1 = R_local[2]
            gfx2, gfy2 = _to_global(R_local[3], R_local[4]); gmz2 = R_local[5]
            gfxm, gfym = _to_global(R_local[6], R_local[7]); gmzm = R_local[8]

            P_vec[dpn*ia]   += gfx1; P_vec[dpn*ia+1] += gfy1; P_vec[dpn*ia+2] += gmz1
            P_vec[dpn*ib]   += gfx2; P_vec[dpn*ib+1] += gfy2; P_vec[dpn*ib+2] += gmz2
            P_vec[dpn*im]   += gfxm; P_vec[dpn*im+1] += gfym; P_vec[dpn*im+2] += gmzm


# ══════════════════════════════════════════════════════════════════════════════
#  Main entry point
# ══════════════════════════════════════════════════════════════════════════════

def _build_ns_node_sets(mesh, named_sel_store) -> Dict[int, set]:
    """Build ns_id → set of remapped node IDs for ALL named selections."""
    import gmsh
    orig2new = getattr(mesh, 'orig2new', {})
    result: Dict[int, set] = {}
    for ns in named_sel_store.all():
        node_set: set = set()
        if ns.gmsh_tag >= 0:
            try:
                ntags, _ = gmsh.model.mesh.getNodesForPhysicalGroup(ns.dim, ns.gmsh_tag)[:2]
                for t in ntags:
                    node_set.add(orig2new.get(int(t), int(t)))
            except Exception:
                pass
        if not node_set:
            for etag in ns.tags:
                try:
                    ntags, _ = gmsh.model.mesh.getNodes(ns.dim, etag, includeBoundary=True)[:2]
                    for t in ntags:
                        node_set.add(orig2new.get(int(t), int(t)))
                except Exception:
                    pass
        if node_set:
            result[ns.id] = node_set
    return result


def _build_ns_entity_sets(named_sel_store) -> Dict[int, set]:
    """Build ns_id → set of gmsh entity tags for surface/volume named selections.
    Used for exact element-to-NS assignment by entity tag (avoids boundary node ambiguity)."""
    result: Dict[int, set] = {}
    for ns in named_sel_store.all():
        if ns.tags:
            result[ns.id] = set(ns.tags)
    return result


def _elem_matching_ns_ids_by_entity(elem_entity_tag: int,
                                     ns_entity_sets: Dict[int, set],
                                     ns_ids_to_check) -> List[int]:
    """Return ns_ids that contain elem_entity_tag in their entity set.
    This is the authoritative match for surface/volume groups — each element
    belongs to exactly the geometric surface it was created on."""
    matches = []
    for ns_id in ns_ids_to_check:
        eset = ns_entity_sets.get(ns_id)
        if eset and elem_entity_tag in eset:
            matches.append(ns_id)
    return matches


def _elem_matching_ns_ids(elem_nids, ns_node_sets: Dict[int, set],
                           ns_ids_to_check) -> List[int]:
    """Fallback: return ns_ids whose node set contains ALL element nodes.
    Used for 1D (curve) named selections where entity-tag matching is not available,
    and as fallback when an element has no entity_tag."""
    nset = set(elem_nids)
    matches = []
    for ns_id in ns_ids_to_check:
        ns_set = ns_node_sets.get(ns_id)
        # All nodes must be in the NS — strict ownership, no boundary ambiguity
        if ns_set and nset.issubset(ns_set):
            matches.append(ns_id)
    return matches


def run_beam_truss(mesh, study, material_params: dict,
                   gauss: str = 'Enhanced',
                   named_sel_store=None,
                   mat_assign_store=None,
                   mat_store=None,
                   elem_settings_store=None,
                   element_type: str = None) -> 'SolverResult':   # <<< NEW parameter
    """
    Assemble and solve 2-D stationary beam / truss mechanics.

    element_type: 'Truss' or 'Beam' – if not provided, will be inferred from mesh.
    """
    res = SolverResult()

    if mesh is None or not getattr(mesh, 'nodes', {}):
        res.message = "No mesh — generate a mesh first."; return res

    nodes = mesh.nodes
    elems = mesh.elements
    if not elems:
        res.message = "Mesh has no elements."; return res

    # Detect 1D element type from mesh or use explicit element_type
    sample  = elems[0]
    nn_s    = len(sample.node_ids)
    etype_s = str(getattr(sample, 'etype', '')).lower()
    # If element_type is provided, use it; otherwise fall back to heuristic.
    if element_type:
        is_beam = (element_type == "Beam")
        eorder  = 2 if nn_s == 3 else 1
    else:
        is_beam = 'beam' in etype_s or (nn_s == 3)   # old detection
        eorder  = 2 if nn_s == 3 else 1

    if is_beam and eorder == 2:
        elem_obj = BeamQuadratic1D()
        dpn      = 3
    elif is_beam:
        elem_obj = BeamLinear1D()
        dpn      = 3
    else:
        elem_obj = TrussLinear1D()
        dpn      = 2

    # Node index map
    node_ids = sorted(nodes.keys())
    nid2idx  = {nid: i for i, nid in enumerate(node_ids)}
    N        = len(node_ids)
    ndof     = dpn * N
    res.node_ids = node_ids

    # ── Build node-sets and entity-sets for every named selection ─────────
    ns_node_sets: Dict[int, set] = {}
    ns_entity_sets: Dict[int, set] = {}
    if named_sel_store is not None:
        ns_node_sets   = _build_ns_node_sets(mesh, named_sel_store)
        ns_entity_sets = _build_ns_entity_sets(named_sel_store)

    # ── Material assignments: ns_id → mat params ─────────────────────────
    mat_ns_ids: List[int] = []
    ns_mat_params: Dict[int, dict] = {}
    if mat_assign_store is not None and mat_store is not None:
        for assign in mat_assign_store.all():
            mat = mat_store.by_id(assign.mat_id)
            if mat is None:
                continue
            E   = mat.get_si("E")
            nu  = mat.get_si("nu")
            rho = mat.get_si("rho")
            missing_props = []
            if E  is None: missing_props.append("Young's modulus (E)")
            if nu is None: missing_props.append("Poisson's ratio (ν)")
            if missing_props:
                ns = named_sel_store.get(assign.ns_id) if named_sel_store else None
                ns_name = ns.name if ns else f"NS#{assign.ns_id}"
                res.message = (
                    f"Material assigned to '{ns_name}' is missing: "
                    f"{', '.join(missing_props)}.\n"
                    f"Open Material → Edit and define all required properties.")
                return res
            p = {"E": E, "nu": nu}
            if rho is not None: p["rho"] = rho
            ns_mat_params[assign.ns_id] = p
            if assign.ns_id not in mat_ns_ids:
                mat_ns_ids.append(assign.ns_id)

    # ── Element settings assignments: ns_id → fields ─────────────────────
    es_ns_ids: List[int] = []
    ns_es_fields: Dict[int, dict] = {}
    if elem_settings_store is not None and named_sel_store is not None:
        for entry in elem_settings_store.all():
            if entry.dim != 1:
                continue
            ns_es_fields[entry.ns_id] = entry.fields
            if entry.ns_id not in es_ns_ids:
                es_ns_ids.append(entry.ns_id)

    # ── Per-element assignment check ──────────────────────────────────────
    elem_mat: Dict[int, dict]  = {}
    elem_fields_map: Dict[int, dict] = {}
    missing_mat_elems: List[int] = []
    missing_es_elems:  List[int] = []

    struct_elems = [ei for ei, e in enumerate(elems) if len(e.node_ids) >= 2]

    for ei in struct_elems:
        elem      = elems[ei]
        elem_nids = elem.node_ids
        etag      = getattr(elem, 'entity_tag', 0)

        # Material — use entity-tag matching (exact), fall back to node-set
        mat_matches = (_elem_matching_ns_ids_by_entity(etag, ns_entity_sets, mat_ns_ids)
                       if etag else
                       _elem_matching_ns_ids(elem_nids, ns_node_sets, mat_ns_ids))
        if not mat_matches:
            mat_matches = _elem_matching_ns_ids(elem_nids, ns_node_sets, mat_ns_ids)
        if len(mat_matches) == 0:
            missing_mat_elems.append(ei)
        elif len(mat_matches) > 1:
            logger.warn(f"Element {ei}: matched {len(mat_matches)} material assignments "
                        f"({mat_matches}); using last.")
            elem_mat[ei] = ns_mat_params[mat_matches[-1]]
        else:
            elem_mat[ei] = ns_mat_params[mat_matches[0]]

        # Element settings (cross-section A, plus I_z for beams). Required for
        # BOTH truss and beam: a truss needs A for its axial stiffness. This
        # block was previously guarded by `if is_beam:`, so truss elements
        # never had their settings matched and the assembly loop always
        # reported "no cross-section settings assigned".
        es_matches = (_elem_matching_ns_ids_by_entity(etag, ns_entity_sets, es_ns_ids)
                      if etag else
                      _elem_matching_ns_ids(elem_nids, ns_node_sets, es_ns_ids))
        if not es_matches:
            es_matches = _elem_matching_ns_ids(elem_nids, ns_node_sets, es_ns_ids)
        if len(es_matches) == 0:
            missing_es_elems.append(ei)
        elif len(es_matches) > 1:
            logger.warn(f"Element {ei}: matched {len(es_matches)} element-settings "
                        f"assignments ({es_matches}); using last.")
            elem_fields_map[ei] = ns_es_fields[es_matches[-1]]
        else:
            elem_fields_map[ei] = ns_es_fields[es_matches[0]]

    if missing_mat_elems:
        res.message = (
            f"{len(missing_mat_elems)} element(s) have no material assignment "
            f"(first few: {missing_mat_elems[:5]}).\n"
            "Ensure every curve in the mesh has a material assigned "
            "under Material → Assignment.")
        return res

    if missing_es_elems:
        kind = "beam" if is_beam else "truss"
        props = "A, I_z, beam theory" if is_beam else "A"
        res.message = (
            f"{len(missing_es_elems)} {kind} element(s) have no element-settings assignment "
            f"(first few: {missing_es_elems[:5]}).\n"
            f"Assign cross-section properties ({props}) in "
            "Element Settings → (your Curve Named Selection).")
        return res

    # ── Global stiffness assembly ─────────────────────────────────────────
    K_sp = lil_matrix((ndof, ndof), dtype=float)

    for ei in struct_elems:
        elem = elems[ei]
        nids = elem.node_ids
        if eorder == 2:
            if len(nids) < 3: continue
            n1, n2, n3 = nids[0], nids[1], nids[2]
            if n1 not in nid2idx or n2 not in nid2idx or n3 not in nid2idx: continue
            coords = np.array([nodes[n1].coords, nodes[n2].coords, nodes[n3].coords],
                              dtype=float)
        else:
            if len(nids) < 2: continue
            n1, n2 = nids[0], nids[1]
            if n1 not in nid2idx or n2 not in nid2idx: continue
            coords = np.array([nodes[n1].coords, nodes[n2].coords], dtype=float)

        ep = elem_mat[ei]   # guaranteed by missing-check above
        E  = float(ep['E'])
        nu = float(ep['nu'])

        if is_beam:
            fields = elem_fields_map.get(ei)
            if fields is None: continue
            A_si  = _eval_expr_si(fields.get('A_expr',  '0'), fields.get('A_unit',  'm²'))
            Iz_si = _eval_expr_si(fields.get('Iz_expr', '0'), fields.get('Iz_unit', 'm⁴'))
            # Element Settings store the beam theory under 'theory' (copied from the mesh
            # config); 'beam_theory' is the legacy key. Reading only 'beam_theory' made
            # every stationary beam silently Euler-Bernoulli.
            theory = (fields.get('theory') or fields.get('beam_theory')
                      or 'Euler-Bernoulli')
            if not A_si or not Iz_si: continue
            Ke = elem_obj.Ke_AI(coords, E=E, nu=nu, A=A_si, I=Iz_si, theory=theory)
        else:
            fields = elem_fields_map.get(ei)
            if fields is None:
                res.message = (
                    f"Truss element {ei} has no cross-section settings assigned.\n"
                    "Assign cross-section area (A) in Element Settings → "
                    "(your Curve Named Selection).")
                return res
            A_si = _eval_expr_si(fields.get('A_expr', ''), fields.get('A_unit', 'm²'))
            if not A_si or A_si <= 0:
                res.message = (
                    f"Truss element {ei}: cross-section area (A) is missing or zero.\n"
                    "Define a positive area in Element Settings → "
                    "(your Curve Named Selection).")
                return res
            Ke = elem_obj.Ke(coords, E=E, area=A_si)

        if eorder == 2:
            i1, i2, i3 = nid2idx[n1], nid2idx[n2], nid2idx[n3]
            dofs1 = list(range(dpn*i1, dpn*(i1+1)))
            dofs2 = list(range(dpn*i2, dpn*(i2+1)))
            dofs3 = list(range(dpn*i3, dpn*(i3+1)))
            all_dofs = dofs1 + dofs2 + dofs3
        else:
            i1, i2 = nid2idx[n1], nid2idx[n2]
            dofs1 = list(range(dpn*i1, dpn*(i1+1)))
            dofs2 = list(range(dpn*i2, dpn*(i2+1)))
            all_dofs = dofs1 + dofs2

        for a, da in enumerate(all_dofs):
            for b, db in enumerate(all_dofs):
                K_sp[da, db] += Ke[a, b]

    K_csc = K_sp.tocsc()

    # ── BC and load assembly ───────────────────────────────────────────────
    if study is not None and named_sel_store is not None:
        U_obj, P_vec = _apply_bcs_and_loads(
            study, named_sel_store, mesh, nid2idx, N, dofs_per_node=dpn)
    else:
        U_obj = np.array([None]*ndof, dtype=object)
        P_vec = np.zeros(ndof, dtype=float)

    n_presc = int(np.sum([u is not None for u in U_obj]))
    if n_presc == 0:
        res.message = (
            "No displacement BCs applied — model is a mechanism.\n"
            "Add at least one Displacement BC to a Physical group, then re-run.")
        return res

    logger.info(f"[Beam/Truss] N={N} nodes, DOF={ndof}, dpn={dpn}, prescribed={n_presc}")
    U_full, F_full, known_mask, ok, meth = _sparse_solve(K_csc, U_obj, P_vec)
    if not ok:
        res.message = f"Solver failed: {meth}"; return res

    res.success = True; res.method = meth
    res.U = U_full; res.F = F_full
    res.ux    = U_full[0::dpn]
    res.uy    = U_full[1::dpn]
    res.u_mag = np.sqrt(res.ux**2 + res.uy**2)
    res.node_coords = np.array([nodes[nid].coords for nid in node_ids])
    if dpn == 3:
        res.ur = U_full[2::dpn]

    # ── Reaction force extraction ──────────────────────────────────────────
    res.reaction_forces, res.reaction_totals = _extract_reactions(
        F_full, known_mask, nid2idx, node_ids, study, named_sel_store,
        dofs_per_node=dpn)

    res.element_family = 'beam' if is_beam else 'truss'

    # ── Beams: stress / strain are UNDEFINED, not zero ────────────────────
    # A beam's section response is bending + axial + shear; recovering a
    # single through-thickness stress or strain needs a section-point
    # location (y/h) and a recovery scheme this model doesn't have. The old
    # code here fed the end-node axial displacement difference through
    # sigma = E*eps — that ignores bending entirely and produced numbers that
    # look authoritative but aren't. Those fields are now NaN so downstream
    # code (tables, plots, pickers) can tell "not defined" from "zero".
    if is_beam:
        ne = len(elems)
        _nan_n = lambda: np.full(N, np.nan)
        _nan_e = lambda: np.full(ne, np.nan)
        for a in BEAM_UNDEFINED_NODE_ATTRS: setattr(res, a, _nan_n())
        for a in BEAM_UNDEFINED_ELEM_ATTRS: setattr(res, a, _nan_e())
        react_lines = _reaction_summary_lines(res.reaction_totals, named_sel_store)
        react_str = ("\n" + "\n".join(react_lines)) if react_lines else ""
        etype_label = 'Beam (quadratic)' if eorder == 2 else 'Beam (linear)'
        res.message = (
            f"Solved ✓  |  {N} nodes · {ne} elements · {etype_label} · {meth}\n"
            f"  max |u| = {res.u_mag.max():.6g} m    "
            f"  max |Rz| = {np.abs(res.ur).max():.6g} rad"
            f"{react_str}")
        res.success = True
        return res

    # ── Axial stress recovery for truss ───────────────────────────────────
    ne = len(elems)
    sxx_e = np.zeros(ne)
    vm_e  = np.zeros(ne)
    vm_n  = np.zeros(N); cnt_n = np.zeros(N)

    for ei in struct_elems:
        elem = elems[ei]
        nids = elem.node_ids
        n1, n2 = nids[0], nids[1]
        if n1 not in nid2idx or n2 not in nid2idx: continue
        i1, i2 = nid2idx[n1], nid2idx[n2]
        coords = np.array([nodes[n1].coords, nodes[n2].coords], dtype=float)
        c, s  = _elem_cs(coords[0], coords[1])
        L     = _elem_length(coords[0], coords[1])

        ep = elem_mat[ei]
        E  = float(ep['E'])

        u1x, u1y = U_full[dpn*i1],   U_full[dpn*i1+1]
        u2x, u2y = U_full[dpn*i2],   U_full[dpn*i2+1]
        u1_axial  = c*u1x + s*u1y
        u2_axial  = c*u2x + s*u2y
        eps_axial = (u2_axial - u1_axial) / L if L > 1e-30 else 0.0

        fields = elem_fields_map.get(ei)
        if fields is not None:
            A_si = _eval_expr_si(fields.get('A_expr', '0'), fields.get('A_unit', 'm²'))
            A = A_si if (A_si and A_si > 0) else 1.0
        else:
            A = 1.0

        sigma = E * eps_axial
        sxx_e[ei] = sigma
        vm_e[ei]  = abs(sigma)
        vm_n[i1] += abs(sigma); cnt_n[i1] += 1
        vm_n[i2] += abs(sigma); cnt_n[i2] += 1

    c_arr = np.maximum(cnt_n, 1)
    m = cnt_n > 0
    res.elem_sxx    = sxx_e
    res.elem_vmises = vm_e
    res.elem_syy    = np.zeros(ne); res.elem_sxy = np.zeros(ne)
    res.node_sxx    = np.where(m, vm_n/c_arr, 0.)
    res.node_vmises = res.node_sxx.copy()
    res.node_syy    = np.zeros(N); res.node_sxy = np.zeros(N)

    # ── Strains & principal stresses (1-D / uniaxial) ─────────────────────
    exx_n = np.zeros(N)
    for ei in struct_elems:
        elem = elems[ei]
        nids = elem.node_ids
        n1, n2 = nids[0], nids[1]
        if n1 not in nid2idx or n2 not in nid2idx: continue
        i1, i2 = nid2idx[n1], nid2idx[n2]
        ep  = elem_mat[ei]
        E_e = float(ep['E'])
        eps = sxx_e[ei] / E_e
        exx_n[i1] += eps; exx_n[i2] += eps

    res.node_exx    = np.where(m, exx_n / c_arr, 0.)
    res.node_eyy    = np.zeros(N)
    res.node_exy    = np.zeros(N)
    sx_n = res.node_sxx.copy()
    res.node_s1     = np.maximum(sx_n, 0.)
    res.node_s2     = np.zeros(N)
    res.node_s3     = np.minimum(sx_n, 0.)
    res.node_tresca = np.abs(sx_n)
    elem_exx_arr = np.zeros(ne)
    for ei in struct_elems:
        ep  = elem_mat[ei]
        E_e = float(ep['E'])
        elem_exx_arr[ei] = sxx_e[ei] / E_e
    res.elem_exx    = elem_exx_arr
    res.elem_eyy    = np.zeros(ne)
    res.elem_exy    = np.zeros(ne)
    res.elem_s1     = np.maximum(sxx_e, 0.)
    res.elem_s2     = np.zeros(ne)
    res.elem_s3     = np.minimum(sxx_e, 0.)
    res.elem_tresca = np.abs(sxx_e)

    etype_label = 'Beam (quadratic)' if (is_beam and eorder==2) else \
                  'Beam (linear)'     if is_beam else 'Truss'
    react_lines = _reaction_summary_lines(res.reaction_totals, named_sel_store)
    react_str = ("\n" + "\n".join(react_lines)) if react_lines else ""
    res.message = (
        f"Solved ✓  |  {N} nodes · {ne} elements · {etype_label} · {meth}\n"
        f"  max |u| = {res.u_mag.max():.6g} m    "
        f"  max σ_axial = {np.abs(sxx_e).max():.6g} Pa"
        f"{react_str}")
    res.success = True
    return res

def run_solid_mechanics(mesh, study, material_params: dict,
                        gauss: str = 'Enhanced',
                        named_sel_store=None,
                        mat_assign_store=None,
                        mat_store=None,
                        elem_settings_store=None,
                        study_store=None,
                        coupled_parents: Optional[dict] = None) -> 'SolverResult':
    """
    Assemble and solve 2-D stationary solid mechanics.

    Parameters
    ----------
    mesh                : kernel.Mesh
    study               : data_model.Study or None
    material_params     : (unused — all material data must come from mat_assign_store)
    gauss               : 'Enhanced' | 'Reduced'
    named_sel_store     : NamedSelectionStore singleton
    mat_assign_store    : MaterialAssignmentStore singleton
    elem_settings_store : ElemSettingsStore singleton — provides per-NS
                          planar_state and thickness; REQUIRED for 2D meshes
    study_store         : StudyStore singleton — required to validate a
                          'thermal_strain' coupling load's parent study
    coupled_parents     : {study_id: SolverResult/ThermalResult}, already-solved
                          results from earlier studies in this solve pass —
                          required to actually pull the parent temperature
                          field for a 'thermal_strain' coupling load
    """
    res = SolverResult()

    if mesh is None or not getattr(mesh,'nodes',{}):
        res.message = "No mesh — generate a mesh first."; return res

    nodes  = mesh.nodes    # {nid: MeshNode}
    elems  = mesh.elements # [MeshElement]
    if not elems:
        res.message = "Mesh has no elements."; return res

    # Per-element type resolution — supports mixed meshes (e.g. quad + tri)
    def _elem_type(elem):
        """Return (elem_obj, nn, is_q, eorder) for a single element."""
        nn_e   = len(elem.node_ids)
        etype_e = str(getattr(elem, 'etype', '')).lower()
        is_q_e  = any(k in etype_e for k in ('quad', 'quadrilateral'))
        eorder_e = 2 if ((is_q_e and nn_e >= 8) or (not is_q_e and nn_e >= 6)) else 1
        if   is_q_e and eorder_e == 2: return QuadQuadratic(), 8,  True,  2
        elif is_q_e:                   return QuadLinear(),    4,  True,  1
        elif eorder_e == 2:            return TriQuadratic(),  6,  False, 2
        else:                          return TriLinear(),     3,  False, 1

    # Node index map
    node_ids = sorted(nodes.keys())
    nid2idx  = {nid: i for i,nid in enumerate(node_ids)}
    N        = len(node_ids)
    ndof     = 2 * N
    res.node_ids = node_ids

    # ── Build node-sets and entity-sets for every named selection ─────────
    ns_node_sets: Dict[int, set] = {}
    ns_entity_sets: Dict[int, set] = {}
    if named_sel_store is not None:
        ns_node_sets   = _build_ns_node_sets(mesh, named_sel_store)
        ns_entity_sets = _build_ns_entity_sets(named_sel_store)

    # ── Material assignments: ns_id → mat params ─────────────────────────
    mat_ns_ids: List[int] = []
    ns_mat_params: Dict[int, dict] = {}
    if mat_assign_store is not None and mat_store is not None:
        for assign in mat_assign_store.all():
            mat = mat_store.by_id(assign.mat_id)
            if mat is None:
                continue
            E   = mat.get_si("E")
            nu  = mat.get_si("nu")
            rho = mat.get_si("rho")
            alpha = mat.get_si("alpha")
            missing_props = []
            if E  is None: missing_props.append("Young's modulus (E)")
            if nu is None: missing_props.append("Poisson's ratio (ν)")
            if missing_props:
                ns = named_sel_store.get(assign.ns_id) if named_sel_store else None
                ns_name = ns.name if ns else f"NS#{assign.ns_id}"
                res.message = (
                    f"Material assigned to '{ns_name}' is missing: "
                    f"{', '.join(missing_props)}.\n"
                    f"Open Material → Edit and define all required properties.")
                return res
            p = {"E": E, "nu": nu}
            if rho is not None: p["rho"] = rho
            if alpha is not None: p["alpha"] = alpha
            ns_mat_params[assign.ns_id] = p
            if assign.ns_id not in mat_ns_ids:
                mat_ns_ids.append(assign.ns_id)


    # ── Element settings assignments: ns_id → fields ─────────────────────
    es_ns_ids: List[int] = []
    ns_es_fields: Dict[int, dict] = {}
    if elem_settings_store is not None and named_sel_store is not None:
        for entry in elem_settings_store.all():
            if entry.dim != 2:
                continue
            ns_es_fields[entry.ns_id] = entry.fields
            if entry.ns_id not in es_ns_ids:
                es_ns_ids.append(entry.ns_id)

    # ── Per-element assignment check ──────────────────────────────────────
    total = len(elems)
    elem_mat:   Dict[int, dict]  = {}
    elem_ps:    Dict[int, str]   = {}
    elem_t:     Dict[int, float] = {}
    elem_gauss: Dict[int, str]   = {}
    missing_mat_elems: List[int] = []
    missing_es_elems:  List[int] = []

    for ei, elem in enumerate(elems):
        elem_nids = elem.node_ids[:_elem_type(elem)[1]]
        etag      = getattr(elem, 'entity_tag', 0)

        # Material — entity-tag match first (exact), node-set fallback
        mat_matches = (_elem_matching_ns_ids_by_entity(etag, ns_entity_sets, mat_ns_ids)
                       if etag else [])
        if not mat_matches:
            mat_matches = _elem_matching_ns_ids(elem_nids, ns_node_sets, mat_ns_ids)
        if len(mat_matches) == 0:
            missing_mat_elems.append(ei)
        elif len(mat_matches) > 1:
            logger.warn(f"Element {ei}: matched {len(mat_matches)} material assignments "
                        f"({mat_matches}); using last.")
            elem_mat[ei] = ns_mat_params[mat_matches[-1]]
        else:
            elem_mat[ei] = ns_mat_params[mat_matches[0]]

        # Element settings — entity-tag match first, node-set fallback
        es_matches = (_elem_matching_ns_ids_by_entity(etag, ns_entity_sets, es_ns_ids)
                      if etag else [])
        if not es_matches:
            es_matches = _elem_matching_ns_ids(elem_nids, ns_node_sets, es_ns_ids)
        if len(es_matches) == 0:
            missing_es_elems.append(ei)
        elif len(es_matches) > 1:
            logger.warn(f"Element {ei}: matched {len(es_matches)} element-settings "
                        f"assignments ({es_matches}); using last.")
            f = ns_es_fields[es_matches[-1]]
            _ps  = f.get('planar_state')
            _tsi = _eval_expr_si(f.get('thickness_expr',''), f.get('thickness_unit','m'))
            _int = f.get('integration')
            if not _ps or not _tsi or _tsi <= 0 or not _int:
                missing = ([f"planar state"] if not _ps else []) +                           ([f"thickness"] if (not _tsi or _tsi <= 0) else []) +                           ([f"integration scheme"] if not _int else [])
                res.message = (f"Element settings for element {ei} are incomplete: "
                               f"{', '.join(missing)} not defined.")
                return res
            elem_ps[ei]    = _ps
            elem_t[ei]     = _tsi
            elem_gauss[ei] = _int
        else:
            f = ns_es_fields[es_matches[0]]
            _ps  = f.get('planar_state')
            _tsi = _eval_expr_si(f.get('thickness_expr',''), f.get('thickness_unit','m'))
            _int = f.get('integration')
            if not _ps or not _tsi or _tsi <= 0 or not _int:
                missing = ([f"planar state"] if not _ps else []) +                           ([f"thickness"] if (not _tsi or _tsi <= 0) else []) +                           ([f"integration scheme"] if not _int else [])
                res.message = (f"Element settings for element {ei} are incomplete: "
                               f"{', '.join(missing)} not defined.")
                return res
            elem_ps[ei]    = _ps
            elem_t[ei]     = _tsi
            elem_gauss[ei] = _int

    if missing_mat_elems:
        res.message = (
            f"{len(missing_mat_elems)} of {total} elements have no material assignment "
            f"(first few: {missing_mat_elems[:5]}).\n"
            "Ensure every surface in the mesh has a material assigned "
            "under Material → Assignment.")
        return res

    if missing_es_elems:
        res.message = (
            f"{len(missing_es_elems)} of {total} elements have no element-settings assignment "
            f"(first few: {missing_es_elems[:5]}).\n"
            "Assign planar state and thickness in "
            "Element Settings → (your Surface Named Selection).")
        return res

    logger.info(f"Material+ES map: {total} elements fully assigned")

    # ── Cross-study coupling: thermal_strain load (from a Heat Transfer parent) ──
    # Drives thermal expansion/contraction from another (already-solved) study's
    # temperature field: eigenstrain ε_th = α·(T − T_ref), assembled into an
    # equivalent nodal force F_th = ∫ B^T·D·α·(T−T_ref)·m dV, m=[1,1,0]ᵀ for
    # isotropic expansion. This is a steady-state field (no time derivative
    # involved), so — unlike the transient case, which samples T at the
    # child's evolving simulation time — a single sample is enough: a
    # stationary parent's field is constant for all t; a transient parent is
    # sampled at t=0 by convention (this study has no time axis of its own).
    thermal_load, thermal_sampler = _resolve_coupling_load(
        study, 'thermal_strain', 'Heat Transfer', study_store, coupled_parents)
    T_ref = 293.15
    T_field = None
    if thermal_load is not None:
        T_ref = _eval_expr_si(thermal_load.get('T_ref_expr', '293.15'),
                              thermal_load.get('T_ref_unit', 'K')) or 293.15
        T_field = thermal_sampler.sample('T', 0.0)
        if T_field is None:
            logger.warn("'thermal_strain' load's parent study has no temperature "
                        "field available — coupling term skipped for this solve.")
    _m_vec = np.array([1., 1., 0.])   # isotropic thermal eigenstrain direction

    # ── Sparse stiffness assembly ──────────────────────────────────────────
    K_sp = lil_matrix((ndof, ndof), dtype=float)
    F_thermal = np.zeros(ndof, dtype=float)
    for ei, elem in enumerate(elems):
        elem_obj_e, nn_e, is_q_e, _ = _elem_type(elem)
        nids = elem.node_ids[:nn_e]
        if len(nids) < nn_e: continue
        coords = np.array([nodes[n].coords for n in nids], dtype=float)
        idxs   = [nid2idx[n] for n in nids]

        ep   = elem_mat[ei]       # guaranteed by missing-check above
        E_e  = float(ep['E'])
        nu_e = float(ep['nu'])
        ps_e = elem_ps[ei]
        t_e  = elem_t[ei]
        g_e  = elem_gauss[ei]
        D_e  = _D(E_e, nu_e, ps_e)

        Ke   = elem_obj_e.Ke(coords, D_e, t_e, g_e)
        dofs = []
        for n in nids: dofs += [2*nid2idx[n], 2*nid2idx[n]+1]
        for a,da in enumerate(dofs):
            for b,db in enumerate(dofs): K_sp[da,db] += Ke[a,b]

        if T_field is not None and ep.get('alpha') is not None:
            alpha_e = _alpha_inplane(ep['alpha'], nu_e, ps_e)   # (1+nu)*alpha for plane strain
            gp, gw = elem_obj_e.gauss_quadrature(g_e)
            area_factor = 0.5 if not is_q_e else 1.0   # matches elem_obj_e.Ke's own convention
            W_e = np.zeros((len(dofs), nn_e))
            for (xi, eta), w in zip(gp, gw):
                B, dJ = elem_obj_e.B_matrix(coords, xi, eta)
                N_sf  = elem_obj_e.shape_functions(xi, eta)
                contrib = area_factor*w*t_e*alpha_e*(B.T @ D_e @ _m_vec)*abs(dJ)
                W_e += np.outer(contrib, N_sf)
            dT_e = np.array([T_field[i] for i in idxs]) - T_ref
            F_e = W_e @ dT_e
            for k, gi in enumerate(dofs):
                F_thermal[gi] += F_e[k]
    K_csc = K_sp.tocsc()

    if thermal_load is not None and T_field is not None:
        logger.info(f"[Solid] thermal_strain coupling active — "
                    f"T_ref={T_ref:.6g} K, max |F_th|={np.abs(F_thermal).max():.6g} N")

    # ── BC and load assembly ───────────────────────────────────────────────
    if study is not None and named_sel_store is not None:
        U_obj, P_vec = _apply_bcs_and_loads(study, named_sel_store, mesh, nid2idx, N)
    else:
        U_obj = np.array([None]*ndof, dtype=object)
        P_vec = np.zeros(ndof, dtype=float)
    P_vec = P_vec + F_thermal

    n_presc = int(np.sum([u is not None for u in U_obj]))
    if n_presc == 0:
        res.message = ("No displacement BCs applied — model is a mechanism.\n"
                       "Add at least one Displacement BC to a Physical group, "
                       "then re-run.")
        return res

    print(f"[Solver] N={N} nodes, DOF={ndof}, prescribed={n_presc}, free={ndof-n_presc}")
    U_full, F_full, known_mask, ok, meth = _sparse_solve(K_csc, U_obj, P_vec)
    if not ok:
        res.message = f"Solver failed: {meth}"; return res

    res.success = True; res.method = meth
    res.U = U_full; res.F = F_full
    res.ux    = U_full[0::2]; res.uy = U_full[1::2]
    res.u_mag = np.sqrt(res.ux**2 + res.uy**2)
    res.node_coords = np.array([nodes[nid].coords for nid in node_ids])

    # ── Reaction force extraction ──────────────────────────────────────────
    res.reaction_forces, res.reaction_totals = _extract_reactions(
        F_full, known_mask, nid2idx, node_ids, study, named_sel_store,
        dofs_per_node=2)

    # ── Post-processing: per-node stress recovery matching post.py ─────────
    #
    # post.py evaluates stress at each element's LOCAL NODE positions (NOT at
    # Gauss pts — those lines are commented out).  The extrapolation matrix
    # machinery is also dead code (early `return return_array` before it).
    # So the exact match is:
    #   • For each element, iterate over its local node coordinates
    #   • Evaluate B-matrix stress at each local node position
    #   • Store these raw per-node values as elem_nodal_*
    #   • With averaging ON:  shared nodes accumulate sum/count → averaged values
    #                         → smooth continuous field (post.py "On")
    #   • With averaging OFF: each element keeps its own per-node values
    #                         → shape-function interpolation within element,
    #                         discontinuous at boundaries (post.py "Off")

    # Local-node reference coords are resolved per element inside the loop.
    _LOCAL_NODES = {
        # (is_q, eorder) -> reference coords
        (False, 1): np.array([(0,0),(1,0),(0,1)], dtype=float),
        (False, 2): np.array([(0,0),(1,0),(0,1),(0.5,0),(0.5,0.5),(0,0.5)], dtype=float),
        (True,  1): np.array([(-1,-1),(1,-1),(1,1),(-1,1)], dtype=float),
        (True,  2): np.array([(-1,-1),(1,-1),(1,1),(-1,1),
                               (0,-1),(1,0),(0,1),(-1,0)], dtype=float),
    }

    ne    = len(elems)
    sxx_e = np.zeros(ne); syy_e=np.zeros(ne); sxy_e=np.zeros(ne); vm_e=np.zeros(ne)
    exx_e = np.zeros(ne); eyy_e=np.zeros(ne); exy_e=np.zeros(ne)
    s1_e  = np.zeros(ne); s2_e =np.zeros(ne); s3_e =np.zeros(ne); trc_e=np.zeros(ne)
    vm_n  = np.zeros(N);  sxx_n=np.zeros(N);  syy_n=np.zeros(N);  sxy_n=np.zeros(N)
    exx_n = np.zeros(N);  eyy_n=np.zeros(N);  exy_n=np.zeros(N)
    s1_n  = np.zeros(N);  s2_n =np.zeros(N);  s3_n =np.zeros(N);  trc_n=np.zeros(N)
    cnt_n = np.zeros(N)
    en_vm  = [None] * ne; en_sxx = [None] * ne; en_syy = [None] * ne; en_sxy = [None] * ne
    en_exx = [None] * ne; en_eyy = [None] * ne; en_exy = [None] * ne
    en_s1  = [None] * ne; en_s2  = [None] * ne; en_s3  = [None] * ne; en_trc = [None] * ne
    elem_gauss_map_out: Dict[int, str] = {}

    for ei, elem in enumerate(elems):
        elem_obj_ei, nn_ei, is_q_ei, eorder_ei = _elem_type(elem)
        _local_nodes = _LOCAL_NODES[(is_q_ei, eorder_ei)]
        nids  = elem.node_ids[:nn_ei]
        if len(nids) < nn_ei: continue
        coords = np.array([nodes[n].coords for n in nids], dtype=float)
        idxs   = [nid2idx[n] for n in nids]
        u_e    = np.zeros(2*nn_ei)
        for a, i in enumerate(idxs):
            u_e[2*a] = U_full[2*i]; u_e[2*a+1] = U_full[2*i+1]

        ep    = elem_mat[ei]
        E_ei  = float(ep['E'])
        nu_ei = float(ep['nu'])
        ps_ei = elem_ps[ei]
        g_ei  = elem_gauss[ei]
        D_ei  = _D(E_ei, nu_ei, ps_ei)
        elem_gauss_map_out[ei] = g_ei

        # Evaluate stress at each local node position (post.py approach)
        raw_sxx = []; raw_syy = []; raw_sxy = []; raw_vm = []
        raw_exx = []; raw_eyy = []; raw_exy = []
        raw_s1  = []; raw_s2  = []; raw_s3  = []; raw_trc = []
        alpha_ei = ep.get('alpha')
        for (xi, eta) in _local_nodes:
            try:
                B_ei, _ = elem_obj_ei.B_matrix(coords, float(xi), float(eta))
                strain_vec = B_ei @ u_e          # engineering (total) strain [exx, eyy, gxy]
                exx_c, eyy_c, gxy_c = float(strain_vec[0]), float(strain_vec[1]), float(strain_vec[2])
                # Subtract the thermal eigenstrain before recovering stress —
                # F_thermal (equivalent nodal force) only makes the global
                # displacement solution correct; per-element stress must
                # still be evaluated from the ELASTIC strain
                # (total - thermal), matching the transient solver's
                # _make_solid_snapshot(). Without this, stress here silently
                # ignores any active thermal_strain coupling load.
                eps_th_vec = np.zeros(3)
                dT_c = 0.0
                if T_field is not None and alpha_ei is not None:
                    N_sf = elem_obj_ei.shape_functions(float(xi), float(eta))
                    T_c  = float(N_sf @ np.array([T_field[i] for i in idxs]))
                    dT_c = T_c - T_ref
                    # plane strain: (1+nu)*alpha, see _alpha_inplane
                    eps_th_vec = _alpha_inplane(alpha_ei, nu_ei, ps_ei) * dT_c * np.array([1., 1., 0.])
                stress = D_ei @ (strain_vec - eps_th_vec)
                sx, sy, sxy_c = float(stress[0]), float(stress[1]), float(stress[2])
                sz = _sigma_z(E_ei, nu_ei, alpha_ei, dT_c, sx, sy, ps_ei)
                vm_c = math.sqrt(max(0., 0.5*(
                    (sx-sy)**2 + (sy-sz)**2 + (sz-sx)**2 + 6*sxy_c**2)))
                # 3-D stress tensor eigenvalues → sorted principal stresses
                T = np.array([[sx, sxy_c, 0.], [sxy_c, sy, 0.], [0., 0., sz]])
                eigv = np.linalg.eigvalsh(T)
                s1_c, s2_c, s3_c = float(eigv[2]), float(eigv[1]), float(eigv[0])
                trc_c = max(abs(s1_c-s2_c), abs(s2_c-s3_c), abs(s3_c-s1_c))
                raw_sxx.append(sx);    raw_syy.append(sy);    raw_sxy.append(sxy_c)
                raw_vm.append(vm_c)
                raw_exx.append(exx_c); raw_eyy.append(eyy_c); raw_exy.append(gxy_c)
                raw_s1.append(s1_c);   raw_s2.append(s2_c);   raw_s3.append(s3_c)
                raw_trc.append(trc_c)
            except Exception:
                raw_sxx.append(0.); raw_syy.append(0.)
                raw_sxy.append(0.); raw_vm.append(0.)
                raw_exx.append(0.); raw_eyy.append(0.); raw_exy.append(0.)
                raw_s1.append(0.);  raw_s2.append(0.);  raw_s3.append(0.)
                raw_trc.append(0.)

        nodal_vm  = np.array(raw_vm)
        nodal_sxx = np.array(raw_sxx)
        nodal_syy = np.array(raw_syy)
        nodal_sxy = np.array(raw_sxy)
        nodal_exx = np.array(raw_exx)
        nodal_eyy = np.array(raw_eyy)
        nodal_exy = np.array(raw_exy)
        nodal_s1  = np.array(raw_s1)
        nodal_s2  = np.array(raw_s2)
        nodal_s3  = np.array(raw_s3)
        nodal_trc = np.array(raw_trc)

        en_vm[ei]  = nodal_vm
        en_sxx[ei] = nodal_sxx
        en_syy[ei] = nodal_syy
        en_sxy[ei] = nodal_sxy
        en_exx[ei] = nodal_exx
        en_eyy[ei] = nodal_eyy
        en_exy[ei] = nodal_exy
        en_s1[ei]  = nodal_s1
        en_s2[ei]  = nodal_s2
        en_s3[ei]  = nodal_s3
        en_trc[ei] = nodal_trc

        sxx_e[ei] = float(np.mean(nodal_sxx))
        syy_e[ei] = float(np.mean(nodal_syy))
        sxy_e[ei] = float(np.mean(nodal_sxy))
        vm_e[ei]  = float(np.mean(nodal_vm))
        exx_e[ei] = float(np.mean(nodal_exx))
        eyy_e[ei] = float(np.mean(nodal_eyy))
        exy_e[ei] = float(np.mean(nodal_exy))
        s1_e[ei]  = float(np.mean(nodal_s1))
        s2_e[ei]  = float(np.mean(nodal_s2))
        s3_e[ei]  = float(np.mean(nodal_s3))
        trc_e[ei] = float(np.mean(nodal_trc))

        # Accumulate nodal sums for cross-element averaging
        n_corner = min(len(idxs), len(nodal_vm))
        for ci in range(n_corner):
            i = idxs[ci]
            sxx_n[i] += nodal_sxx[ci]; syy_n[i] += nodal_syy[ci]
            sxy_n[i] += nodal_sxy[ci]; vm_n[i]  += nodal_vm[ci]
            exx_n[i] += nodal_exx[ci]; eyy_n[i] += nodal_eyy[ci]; exy_n[i] += nodal_exy[ci]
            s1_n[i]  += nodal_s1[ci];  s2_n[i]  += nodal_s2[ci];  s3_n[i]  += nodal_s3[ci]
            trc_n[i] += nodal_trc[ci]
            cnt_n[i] += 1

    c = np.maximum(cnt_n, 1); m = cnt_n > 0
    res.elem_sxx=sxx_e; res.elem_syy=syy_e; res.elem_sxy=sxy_e; res.elem_vmises=vm_e
    res.elem_exx=exx_e; res.elem_eyy=eyy_e; res.elem_exy=exy_e
    res.elem_s1=s1_e;   res.elem_s2=s2_e;   res.elem_s3=s3_e;   res.elem_tresca=trc_e
    res.node_vmises = np.where(m, vm_n/c,  0.)
    res.node_sxx    = np.where(m, sxx_n/c, 0.)
    res.node_syy    = np.where(m, syy_n/c, 0.)
    res.node_sxy    = np.where(m, sxy_n/c, 0.)
    res.node_exx    = np.where(m, exx_n/c, 0.)
    res.node_eyy    = np.where(m, eyy_n/c, 0.)
    res.node_exy    = np.where(m, exy_n/c, 0.)
    res.node_s1     = np.where(m, s1_n/c,  0.)
    res.node_s2     = np.where(m, s2_n/c,  0.)
    res.node_s3     = np.where(m, s3_n/c,  0.)
    res.node_tresca = np.where(m, trc_n/c, 0.)
    _zero = np.zeros(1)
    res.elem_nodal_vmises = [v if v is not None else _zero for v in en_vm]
    res.elem_nodal_sxx    = [v if v is not None else _zero for v in en_sxx]
    res.elem_nodal_syy    = [v if v is not None else _zero for v in en_syy]
    res.elem_nodal_sxy    = [v if v is not None else _zero for v in en_sxy]
    res.elem_nodal_exx    = [v if v is not None else _zero for v in en_exx]
    res.elem_nodal_eyy    = [v if v is not None else _zero for v in en_eyy]
    res.elem_nodal_exy    = [v if v is not None else _zero for v in en_exy]
    res.elem_nodal_s1     = [v if v is not None else _zero for v in en_s1]
    res.elem_nodal_s2     = [v if v is not None else _zero for v in en_s2]
    res.elem_nodal_s3     = [v if v is not None else _zero for v in en_s3]
    res.elem_nodal_tresca = [v if v is not None else _zero for v in en_trc]
    res.elem_gauss_map    = elem_gauss_map_out

    react_lines = _reaction_summary_lines(res.reaction_totals, named_sel_store)
    react_str = ("\n" + "\n".join(react_lines)) if react_lines else ""
    res.message = (
        f"Solved ✓  |  {N} nodes · {ne} elements · method: {meth}\n"
        f"  max |u| = {res.u_mag.max():.6g} m    "
        f"  max σ_VM = {res.node_vmises.max():.6g} Pa"
        f"{react_str}")
    return res

# ══════════════════════════════════════════════════════════════════════════════
#  THERMAL ELEMENT CLASSES
#  Heat conduction: K_e = ∫ t · B_th^T · k_mat · B_th dV
#  where B_th = [∂N/∂x; ∂N/∂y]   (2×nn matrix, scalar DOF per node)
#  k_mat = k * I₂   (isotropic: k_mat = [[k,0],[0,k]])
# ══════════════════════════════════════════════════════════════════════════════

class ThermalTriLinear:
    """T3 — 3-node linear triangle, 1 DOF (temperature) per node."""
    def dshape_dxi(self, xi, eta):  return np.array([-1., 1., 0.])
    def dshape_deta(self, xi, eta): return np.array([-1., 0., 1.])

    def gauss_quadrature(self, gauss):
        if gauss == 'Reduced':
            return np.array([[1/3, 1/3]]), np.array([1.])
        return np.array([[.5,.5],[.5,0.],[0.,.5]]), np.array([1/3, 1/3, 1/3])

    def _BthdetJ(self, nodes, xi, eta):
        """Return (B_th [2×3], detJ) where B_th rows are [dN/dx, dN/dy]."""
        dxi  = self.dshape_dxi(xi, eta)
        deta = self.dshape_deta(xi, eta)
        J = np.zeros((2, 2))
        for i in range(3):
            J[0,0] += dxi[i]*nodes[i,0];  J[0,1] += dxi[i]*nodes[i,1]
            J[1,0] += deta[i]*nodes[i,0]; J[1,1] += deta[i]*nodes[i,1]
        detJ = np.linalg.det(J); invJ = np.linalg.inv(J)
        B = np.zeros((2, 3))
        for i in range(3):
            B[0,i] = invJ[0,0]*dxi[i] + invJ[0,1]*deta[i]
            B[1,i] = invJ[1,0]*dxi[i] + invJ[1,1]*deta[i]
        return B, detJ

    def Ke(self, nodes, k, t, gauss):
        gp, gw = self.gauss_quadrature(gauss)
        K = np.zeros((3, 3))
        for (xi, eta), w in zip(gp, gw):
            B, dJ = self._BthdetJ(nodes, xi, eta)
            K += 0.5 * w * t * k * (B.T @ B) * abs(dJ)
        return K

    def B_th(self, nodes, xi, eta):
        return self._BthdetJ(nodes, xi, eta)

    def shape_functions(self, xi, eta):
        return np.array([1-xi-eta, xi, eta])

    def N_vec(self, nodes, xi, eta):
        return self.shape_functions(xi, eta)   # shape (3,)


class ThermalTriQuadratic:
    """T6 — 6-node quadratic triangle, 1 DOF per node."""
    def dshape_dxi(self, xi, eta):
        return np.array([-3+4*(xi+eta), 4*xi-1, 0., 4-4*eta-8*xi, 4*eta, -4*eta])
    def dshape_deta(self, xi, eta):
        return np.array([-3+4*(xi+eta), 0., 4*eta-1, -4*xi, 4*xi, 4-4*xi-8*eta])

    def shape_functions(self, xi, eta):
        return np.array([
            (1-xi-eta)*(2*(1-xi-eta)-1),
            xi*(2*xi-1),
            eta*(2*eta-1),
            4*xi*(1-xi-eta),
            4*xi*eta,
            4*eta*(1-xi-eta),
        ])

    def gauss_quadrature(self, gauss):
        if gauss == 'Reduced':
            return np.array([[.5,.5],[.5,0.],[0.,.5]]), np.array([1/3, 1/3, 1/3])
        return (np.array([[1/3,1/3],[3/5,1/5],[1/5,3/5],[1/5,1/5]]),
                np.array([-27/48, 25/48, 25/48, 25/48]))

    def _BthdetJ(self, nodes, xi, eta):
        dxi  = self.dshape_dxi(xi, eta)
        deta = self.dshape_deta(xi, eta)
        J = np.zeros((2, 2))
        for i in range(6):
            J[0,0] += dxi[i]*nodes[i,0];  J[0,1] += dxi[i]*nodes[i,1]
            J[1,0] += deta[i]*nodes[i,0]; J[1,1] += deta[i]*nodes[i,1]
        detJ = np.linalg.det(J); invJ = np.linalg.inv(J)
        B = np.zeros((2, 6))
        for i in range(6):
            B[0,i] = invJ[0,0]*dxi[i] + invJ[0,1]*deta[i]
            B[1,i] = invJ[1,0]*dxi[i] + invJ[1,1]*deta[i]
        return B, detJ

    def Ke(self, nodes, k, t, gauss):
        gp, gw = self.gauss_quadrature(gauss)
        K = np.zeros((6, 6))
        for (xi, eta), w in zip(gp, gw):
            B, dJ = self._BthdetJ(nodes, xi, eta)
            K += 0.5 * w * t * k * (B.T @ B) * abs(dJ)
        return K

    def B_th(self, nodes, xi, eta):
        return self._BthdetJ(nodes, xi, eta)

    def N_vec(self, nodes, xi, eta):
        return self.shape_functions(xi, eta)


class ThermalQuadLinear:
    """Q4 — 4-node bilinear quadrilateral, 1 DOF per node."""
    def dshape_dxi(self, xi, eta):
        return 0.25*np.array([eta-1, 1-eta, 1+eta, -1-eta])
    def dshape_deta(self, xi, eta):
        return 0.25*np.array([xi-1, -xi-1, xi+1, -xi+1])

    def shape_functions(self, xi, eta):
        return 0.25*np.array([(1-xi)*(1-eta),(1+xi)*(1-eta),
                               (1+xi)*(1+eta),(1-xi)*(1+eta)])

    def gauss_quadrature(self, gauss):
        if gauss == 'Reduced':
            return np.array([[0., 0.]]), np.array([4.])
        s = 1/np.sqrt(3)
        return np.array([[-s,-s],[s,-s],[s,s],[-s,s]]), np.ones(4)

    def _BthdetJ(self, nodes, xi, eta):
        dxi  = self.dshape_dxi(xi, eta)
        deta = self.dshape_deta(xi, eta)
        J = np.zeros((2, 2))
        for i in range(4):
            J[0,0] += dxi[i]*nodes[i,0];  J[0,1] += dxi[i]*nodes[i,1]
            J[1,0] += deta[i]*nodes[i,0]; J[1,1] += deta[i]*nodes[i,1]
        detJ = np.linalg.det(J); invJ = np.linalg.inv(J)
        B = np.zeros((2, 4))
        for i in range(4):
            B[0,i] = invJ[0,0]*dxi[i] + invJ[0,1]*deta[i]
            B[1,i] = invJ[1,0]*dxi[i] + invJ[1,1]*deta[i]
        return B, detJ

    def Ke(self, nodes, k, t, gauss):
        gp, gw = self.gauss_quadrature(gauss)
        K = np.zeros((4, 4))
        for (xi, eta), w in zip(gp, gw):
            B, dJ = self._BthdetJ(nodes, xi, eta)
            K += w * t * k * (B.T @ B) * abs(dJ)
        return K

    def B_th(self, nodes, xi, eta):
        return self._BthdetJ(nodes, xi, eta)

    def N_vec(self, nodes, xi, eta):
        return self.shape_functions(xi, eta)


class ThermalQuadQuadratic:
    """Q8 — 8-node serendipity quadrilateral, 1 DOF per node."""
    def dshape_dxi(self, xi, eta):
        return np.array([
            (1-eta)*(0.25*xi-0.25)+0.25*(1-eta)*(eta+xi+1),
            -(1-eta)*(-0.25*xi-0.25)-0.25*(1-eta)*(eta-xi+1),
            -(eta+1)*(-0.25*xi-0.25)-0.25*(eta+1)*(-eta-xi+1),
            (eta+1)*(0.25*xi-0.25)+0.25*(eta+1)*(-eta+xi+1),
            -xi*(1-eta), 0.5-0.5*eta**2, -xi*(1+eta), -0.5*(1-eta**2)])

    def dshape_deta(self, xi, eta):
        return np.array([
            (1-eta)*(0.25*xi-0.25)-(0.25*xi-0.25)*(eta+xi+1),
            (1-eta)*(-0.25*xi-0.25)-(-0.25*xi-0.25)*(eta-xi+1),
            -(eta+1)*(-0.25*xi-0.25)+(-0.25*xi-0.25)*(-eta-xi+1),
            -(eta+1)*(0.25*xi-0.25)+(0.25*xi-0.25)*(-eta+xi+1),
            0.5*xi**2-0.5, -2*eta*(0.5*xi+0.5), 0.5-0.5*xi**2, -2*eta*(0.5-0.5*xi)])

    def shape_functions(self, xi, eta):
        return np.array([
            -0.25*(1-xi)*(1-eta)*(1+xi+eta),
            -0.25*(1+xi)*(1-eta)*(1-xi+eta),
            -0.25*(1+xi)*(1+eta)*(1-xi-eta),
            -0.25*(1-xi)*(1+eta)*(1+xi-eta),
            0.5*(1-xi**2)*(1-eta),
            0.5*(1+xi)*(1-eta**2),
            0.5*(1-xi**2)*(1+eta),
            0.5*(1-xi)*(1-eta**2),
        ])

    def gauss_quadrature(self, gauss):
        if gauss == 'Reduced':
            s = 1/np.sqrt(3)
            return np.array([[-s,-s],[s,-s],[s,s],[-s,s]]), np.ones(4)
        pts = np.array([
            [-0.7745966692,-.7745966692],[0.7745966692,-.7745966692],
            [0.7745966692,0.7745966692],[-0.7745966692,0.7745966692],
            [0.,-.7745966692],[0.7745966692,0.],[0.,0.7745966692],[-0.7745966692,0.],[0.,0.]])
        wts = np.array([0.308641975641025]*4+[0.493827160493827]*4+[0.790123456790123])
        return pts, wts

    def _BthdetJ(self, nodes, xi, eta):
        dxi  = self.dshape_dxi(xi, eta)
        deta = self.dshape_deta(xi, eta)
        J = np.zeros((2, 2))
        for i in range(8):
            J[0,0] += dxi[i]*nodes[i,0];  J[0,1] += dxi[i]*nodes[i,1]
            J[1,0] += deta[i]*nodes[i,0]; J[1,1] += deta[i]*nodes[i,1]
        detJ = np.linalg.det(J); invJ = np.linalg.inv(J)
        B = np.zeros((2, 8))
        for i in range(8):
            B[0,i] = invJ[0,0]*dxi[i] + invJ[0,1]*deta[i]
            B[1,i] = invJ[1,0]*dxi[i] + invJ[1,1]*deta[i]
        return B, detJ

    def Ke(self, nodes, k, t, gauss):
        gp, gw = self.gauss_quadrature(gauss)
        K = np.zeros((8, 8))
        for (xi, eta), w in zip(gp, gw):
            B, dJ = self._BthdetJ(nodes, xi, eta)
            K += w * t * k * (B.T @ B) * abs(dJ)
        return K

    def B_th(self, nodes, xi, eta):
        return self._BthdetJ(nodes, xi, eta)

    def N_vec(self, nodes, xi, eta):
        return self.shape_functions(xi, eta)


class ThermalTruss1D:
    """2-node linear truss as a 1-D heat conduction bar — 1 DOF (T) per node.
       K_e = (k * A / L) * [[1, -1], [-1, 1]]
    """
    def Ke(self, coords, k, area):
        c1, c2 = coords[0], coords[1]
        L = _elem_length(c1, c2)
        if L < 1e-30: return np.zeros((2, 2))
        coeff = k * area / L
        return coeff * np.array([[ 1., -1.],
                                  [-1.,  1.]])


def _th_elem_type(elem):
    """Return (thermal_elem_obj, nn, is_q, eorder) for a 2-D thermal element."""
    nn_e    = len(elem.node_ids)
    etype_e = str(getattr(elem, 'etype', '')).lower()
    is_q    = any(k in etype_e for k in ('quad', 'quadrilateral'))
    eorder  = 2 if ((is_q and nn_e >= 8) or (not is_q and nn_e >= 6)) else 1
    if   is_q and eorder == 2: return ThermalQuadQuadratic(), 8,  True,  2
    elif is_q:                 return ThermalQuadLinear(),    4,  True,  1
    elif eorder == 2:          return ThermalTriQuadratic(),  6,  False, 2
    else:                      return ThermalTriLinear(),     3,  False, 1


# ══════════════════════════════════════════════════════════════════════════════
#  Thermal result container
# ══════════════════════════════════════════════════════════════════════════════

class ThermalResult:
    """Stores results from run_heat_transfer()."""
    def __init__(self):
        self.success       = False
        self.message       = ""
        self.method        = ""
        self.kind          = "thermal"       # tag so postproc can identify result type
        self.node_ids:     List[int] = []
        self.T             = np.zeros(0)     # nodal temperatures [K or °C]
        self.node_coords:  Optional[np.ndarray] = None
        # Nodal-averaged temperature gradients [K/m]
        self.node_gx       = np.zeros(0)     # ∂T/∂x
        self.node_gy       = np.zeros(0)     # ∂T/∂y
        self.node_gmag     = np.zeros(0)     # |∇T|
        # Nodal-averaged heat flux [W/m²]
        self.node_qx       = np.zeros(0)     # qx = -k ∂T/∂x
        self.node_qy       = np.zeros(0)     # qy = -k ∂T/∂y
        self.node_qmag     = np.zeros(0)     # |q|
        # Element-mean counterparts
        self.elem_gx       = np.zeros(0)
        self.elem_gy       = np.zeros(0)
        self.elem_gmag     = np.zeros(0)
        self.elem_qx       = np.zeros(0)
        self.elem_qy       = np.zeros(0)
        self.elem_qmag     = np.zeros(0)
        # Per-element per-local-node (for smooth no-averaging rendering)
        self.elem_nodal_T:    list = []
        self.elem_nodal_gx:   list = []
        self.elem_nodal_gy:   list = []
        self.elem_nodal_gmag: list = []
        self.elem_nodal_qx:   list = []
        self.elem_nodal_qy:   list = []
        self.elem_nodal_qmag: list = []
        self.elem_gauss_map:  dict = {}


# ══════════════════════════════════════════════════════════════════════════════
#  Thermal BC/load assembly helpers
# ══════════════════════════════════════════════════════════════════════════════

def _th_nodal_thickness(elems, elem_t: Dict[int, float], node_ids_of) -> Dict[int, float]:
    """Nodal out-of-plane thickness for boundary terms: t_n = mean of the thickness
    (cross-section area for a truss) of all elements that contain node n.
    `node_ids_of(elem)` returns the node ids the solver actually uses for `elem`."""
    acc: Dict[int, List[float]] = {}
    for ei, t_e in elem_t.items():
        for n in node_ids_of(elems[ei]):
            acc.setdefault(n, []).append(t_e)
    return {n: sum(v) / len(v) for n, v in acc.items()}


def _th_apply_bcs_and_loads(study, ns_store, mesh, nid2idx, N,
                             T_global_init: float,
                             node_thk: Optional[Dict[int, float]] = None
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build T_obj (prescribed temperatures, None=free), P_vec (load/flux vector),
    and K_conv (convection stiffness contribution) for a thermal study.

    Boundary terms are integrated per two-node segment of the curve with the segment
    thickness t_s = (t_a + t_b)/2, where t_a, t_b are the nodal thicknesses `node_thk`
    (mean thickness of the elements containing the node, see _th_nodal_thickness).
    A BC dict that carries an explicit 'thickness' key overrides this; without both,
    unit thickness is used.

    Returns (T_obj, P_vec, K_conv_lil)
    """
    import gmsh
    orig2new = getattr(mesh, 'orig2new', {})

    T_obj  = np.array([None] * N, dtype=object)
    P_vec  = np.zeros(N, dtype=float)
    K_conv = lil_matrix((N, N), dtype=float)
    # T_obj stays None (free) until a specific temp_bc prescribes a node.
    # T_global_init is the ambient reference for convection BCs (h·T_inf term),
    # not a Dirichlet BC on every node.

    def _phys_nodes(ns) -> List[int]:
        if ns.gmsh_tag >= 0:
            try:
                node_tags, _ = gmsh.model.mesh.getNodesForPhysicalGroup(ns.dim, ns.gmsh_tag)[:2]
                result = [orig2new.get(int(t), int(t)) for t in node_tags
                          if orig2new.get(int(t), int(t)) in nid2idx]
                if result: return result
            except Exception: pass
        result = set()
        for etag in ns.tags:
            try:
                node_tags, _ = gmsh.model.mesh.getNodes(ns.dim, etag, includeBoundary=True)[:2]
                for t in node_tags:
                    r = orig2new.get(int(t), int(t))
                    if r in nid2idx: result.add(r)
            except Exception: pass
        return list(result)

    nodes = mesh.nodes

    def _seg_thk(bc, na, nb) -> float:
        if 'thickness' in bc:                      # explicit override
            return float(bc['thickness'])
        if node_thk:
            return 0.5 * (node_thk.get(na, 1.0) + node_thk.get(nb, 1.0))
        return 1.0

    for bc in study.bcs:
        kind = bc.get('kind')

        # ── Prescribed temperature (Dirichlet) ────────────────────────────
        if kind == 'temp_bc':
            ns = ns_store.get(bc['ns_id'])
            if ns is None: continue
            T_val = _eval_expr_si(bc.get('T_expr', '0'), bc.get('T_unit', 'K'))
            if T_val is None: T_val = 0.0
            for nid in _phys_nodes(ns):
                T_obj[nid2idx[nid]] = T_val

        # ── Prescribed heat flux (Neumann) — on curves ────────────────────
        elif kind == 'heat_flux':
            ns = ns_store.get(bc['ns_id'])
            if ns is None: continue
            # q_n = normal heat flux [W/m²], positive = into domain
            q_val = _eval_expr_si(bc.get('q_expr', '0'), bc.get('q_unit', 'W/m²'))
            if q_val is None: q_val = 0.0
            # Integrate along boundary segments: F_i = (t_s*L/2)*q  (constant flux, linear N)
            edge_segs = _th_get_edge_segs(ns, mesh, nid2idx, orig2new)
            for na, nb, xa, ya, xb, yb in edge_segs:
                L_seg = math.hypot(xb-xa, yb-ya)
                t_th  = _seg_thk(bc, na, nb)       # segment thickness t_s
                f = 0.5 * L_seg * t_th * q_val
                P_vec[nid2idx[na]] += f
                P_vec[nid2idx[nb]] += f

        # ── Convection BC (Robin) — on curves ─────────────────────────────
        elif kind == 'convection':
            ns = ns_store.get(bc['ns_id'])
            if ns is None: continue
            h     = _eval_expr_si(bc.get('h_expr', '0'), bc.get('h_unit', 'W/(m²·K)'))
            T_inf = _eval_expr_si(bc.get('Tinf_expr', '0'), bc.get('Tinf_unit', 'K'))
            if h is None: h = 0.0
            if T_inf is None: T_inf = 0.0
            edge_segs = _th_get_edge_segs(ns, mesh, nid2idx, orig2new)
            for na, nb, xa, ya, xb, yb in edge_segs:
                L_seg = math.hypot(xb-xa, yb-ya)
                t_th  = _seg_thk(bc, na, nb)       # segment thickness t_s
                ia, ib = nid2idx[na], nid2idx[nb]
                # Consistent convection stiffness (linear N on edge):
                # K_conv_local = h*t*L/6 * [[2,1],[1,2]]
                coeff = h * t_th * L_seg / 6.0
                K_conv[ia, ia] += 2.0 * coeff
                K_conv[ia, ib] +=       coeff
                K_conv[ib, ia] +=       coeff
                K_conv[ib, ib] += 2.0 * coeff
                # Consistent load (h*T_inf*t*L/2 * [1,1]):
                f = h * T_inf * t_th * L_seg / 2.0
                P_vec[ia] += f
                P_vec[ib] += f

    return T_obj, P_vec, K_conv


def _th_get_edge_segs(ns, mesh, nid2idx, orig2new):
    """Collect (na, nb, xa, ya, xb, yb) edge segments for a curve named selection.

    Strategy (mirrors _apply_dist_load):
      1. Iterate mesh line/bar elements whose entity_tag is in ns.tags — exact & fast.
      2. Fallback to gmsh.getNodes sorted by parametric coordinate.
    """
    import gmsh
    nodes = mesh.nodes
    edge_segs = []

    # ── Primary: mesh line elements with matching entity_tag ──────────────
    for elem in mesh.elements:
        etype_str = str(getattr(elem, 'etype', '')).lower()
        if 'line' not in etype_str and 'bar' not in etype_str and 'edge' not in etype_str:
            continue
        if getattr(elem, 'entity_tag', None) not in ns.tags:
            continue
        nn = elem.node_ids
        if len(nn) < 2: continue
        na, nb = int(nn[0]), int(nn[1])
        if na not in nid2idx or nb not in nid2idx: continue
        xa, ya = nodes[na].coords; xb, yb = nodes[nb].coords
        edge_segs.append((na, nb, xa, ya, xb, yb))

    if edge_segs:
        return edge_segs

    # ── Fallback: gmsh API sorted by parametric coordinate ────────────────
    for curve_tag in ns.tags:
        try:
            _gn = gmsh.model.mesh.getNodes(1, curve_tag, includeBoundary=True)
            node_tags  = [int(t) for t in _gn[0]]
            coords_arr = np.array(_gn[1]).reshape(-1, 3)
            # Sort by parametric coord (arc-length); x-sort is wrong for vertical edges
            if len(_gn) > 2 and len(_gn[2]) == len(node_tags):
                sort_idx = np.argsort(np.array(_gn[2]))
            else:
                # Last resort: sort by arc-length from the first node
                c = coords_arr[:, :2]
                dists = np.linalg.norm(c - c[0], axis=1)
                sort_idx = np.argsort(dists)
            node_tags  = [node_tags[i] for i in sort_idx]
            coords_arr = coords_arr[sort_idx]
            for k in range(len(node_tags) - 1):
                na = orig2new.get(node_tags[k],   node_tags[k])
                nb = orig2new.get(node_tags[k+1], node_tags[k+1])
                if na not in nid2idx or nb not in nid2idx: continue
                edge_segs.append((na, nb,
                                  coords_arr[k, 0], coords_arr[k, 1],
                                  coords_arr[k+1, 0], coords_arr[k+1, 1]))
        except Exception:
            pass
    return edge_segs


# ══════════════════════════════════════════════════════════════════════════════
#  Shared: gradient / heat-flux post-processing from a temperature field
# ══════════════════════════════════════════════════════════════════════════════

# Local (reference-element) sample points, per node, used to evaluate
# per-corner gradient/flux/temperature for element-nodal output.
_LOCAL_NODES_TH = {
    (False, 1): np.array([(0,0),(1,0),(0,1)],               dtype=float),
    (False, 2): np.array([(0,0),(1,0),(0,1),(0.5,0),(0.5,0.5),(0,0.5)], dtype=float),
    (True,  1): np.array([(-1,-1),(1,-1),(1,1),(-1,1)],     dtype=float),
    (True,  2): np.array([(-1,-1),(1,-1),(1,1),(-1,1),
                           (0,-1),(1,0),(0,1),(-1,0)],       dtype=float),
}

def _compute_thermal_gradflux(T_full, mesh, nodes, node_ids, nid2idx, N,
                              is_1d_mesh, elem_k, elem_t, elem_gauss,
                              default_gauss='Enhanced'):
    """Compute nodal-averaged and per-element temperature gradient (∇T) and
    heat flux (q = -k·∇T) from a solved temperature field T_full.

    elem_k / elem_t / elem_gauss are dicts keyed by element index (position
    in mesh.elements) giving that element's conductivity, thickness, and
    integration scheme — the same per-element material lookup already done
    once during system assembly, reused here so results stay in step with
    the actual model instead of being recomputed with defaults.

    Returns a dict of arrays/lists ready to be assigned onto a
    ThermalResult (node_gx, node_gy, node_gmag, node_qx, node_qy, node_qmag,
    elem_gx, elem_gy, elem_gmag, elem_qx, elem_qy, elem_qmag,
    elem_nodal_T/gx/gy/gmag/qx/qy/qmag, elem_gauss_map).
    """
    elems = mesh.elements
    ne    = len(elems)
    gx_e  = np.zeros(ne); gy_e = np.zeros(ne)
    qx_e  = np.zeros(ne); qy_e = np.zeros(ne)
    gx_n  = np.zeros(N);  gy_n = np.zeros(N)
    qx_n  = np.zeros(N);  qy_n = np.zeros(N)
    cnt_n = np.zeros(N)
    en_T  = [None]*ne
    en_gx = [None]*ne; en_gy = [None]*ne
    en_qx = [None]*ne; en_qy = [None]*ne
    elem_gauss_map_out: Dict[int,str] = {}

    for ei in range(ne):
        elem = elems[ei]
        k_e  = elem_k.get(ei, 50.)
        t_e  = elem_t.get(ei, 0.01)

        if is_1d_mesh:
            nids = elem.node_ids[:2]
            if len(nids) < 2: continue
            n1, n2 = nids[0], nids[1]
            if n1 not in nid2idx or n2 not in nid2idx: continue
            ia, ib = nid2idx[n1], nid2idx[n2]
            coords = np.array([nodes[n1].coords, nodes[n2].coords], dtype=float)
            c, s   = _elem_cs(coords[0], coords[1])
            L      = _elem_length(coords[0], coords[1])
            dT_axial = (T_full[ib] - T_full[ia]) / L if L > 1e-30 else 0.0
            gx_v = c * dT_axial; gy_v = s * dT_axial
            qx_v = -k_e * gx_v; qy_v = -k_e * gy_v
            gx_e[ei] = gx_v; gy_e[ei] = gy_v
            qx_e[ei] = qx_v; qy_e[ei] = qy_v
            gx_n[ia] += gx_v; gy_n[ia] += gy_v; qx_n[ia] += qx_v; qy_n[ia] += qy_v; cnt_n[ia] += 1
            gx_n[ib] += gx_v; gy_n[ib] += gy_v; qx_n[ib] += qx_v; qy_n[ib] += qy_v; cnt_n[ib] += 1
            elem_gauss_map_out[ei] = 'Enhanced'
        else:
            th_elem_obj, nn_e, is_q_e, eorder_e = _th_elem_type(elem)
            nids   = elem.node_ids[:nn_e]
            if len(nids) < nn_e: continue
            coords = np.array([nodes[n].coords for n in nids], dtype=float)
            idxs   = [nid2idx[n] for n in nids]
            T_e    = T_full[np.array(idxs)]
            g_e_str = elem_gauss.get(ei, default_gauss)
            elem_gauss_map_out[ei] = g_e_str
            _local_nodes = _LOCAL_NODES_TH[(is_q_e, eorder_e)]

            raw_gx = []; raw_gy = []; raw_qx = []; raw_qy = []; raw_T = []
            for (xi, eta) in _local_nodes:
                try:
                    B, _ = th_elem_obj.B_th(coords, float(xi), float(eta))
                    grad = B @ T_e          # [∂T/∂x, ∂T/∂y]
                    gx_c, gy_c = float(grad[0]), float(grad[1])
                    qx_c = -k_e * gx_c; qy_c = -k_e * gy_c
                    N_c = th_elem_obj.N_vec(coords, float(xi), float(eta))
                    T_c = float(N_c @ T_e)
                    raw_gx.append(gx_c); raw_gy.append(gy_c)
                    raw_qx.append(qx_c); raw_qy.append(qy_c)
                    raw_T.append(T_c)
                except Exception:
                    raw_gx.append(0.); raw_gy.append(0.)
                    raw_qx.append(0.); raw_qy.append(0.)
                    raw_T.append(float(T_full[idxs[0]]) if idxs else 0.)

            en_T[ei]  = np.array(raw_T)
            en_gx[ei] = np.array(raw_gx); en_gy[ei] = np.array(raw_gy)
            en_qx[ei] = np.array(raw_qx); en_qy[ei] = np.array(raw_qy)

            gx_e[ei] = float(np.mean(raw_gx)); gy_e[ei] = float(np.mean(raw_gy))
            qx_e[ei] = float(np.mean(raw_qx)); qy_e[ei] = float(np.mean(raw_qy))

            n_corner = min(len(idxs), len(raw_gx))
            for ci in range(n_corner):
                i = idxs[ci]
                gx_n[i] += raw_gx[ci]; gy_n[i] += raw_gy[ci]
                qx_n[i] += raw_qx[ci]; qy_n[i] += raw_qy[ci]
                cnt_n[i] += 1

    c_arr = np.maximum(cnt_n, 1); m = cnt_n > 0
    _zero = np.zeros(1)
    out = {}
    out['node_gx']   = np.where(m, gx_n/c_arr, 0.)
    out['node_gy']   = np.where(m, gy_n/c_arr, 0.)
    out['node_gmag'] = np.sqrt(out['node_gx']**2 + out['node_gy']**2)
    out['node_qx']   = np.where(m, qx_n/c_arr, 0.)
    out['node_qy']   = np.where(m, qy_n/c_arr, 0.)
    out['node_qmag'] = np.sqrt(out['node_qx']**2 + out['node_qy']**2)
    out['elem_gx']   = gx_e; out['elem_gy'] = gy_e
    out['elem_gmag'] = np.sqrt(gx_e**2 + gy_e**2)
    out['elem_qx']   = qx_e; out['elem_qy'] = qy_e
    out['elem_qmag'] = np.sqrt(qx_e**2 + qy_e**2)
    out['elem_nodal_T']    = [v if v is not None else _zero for v in en_T]
    out['elem_nodal_gx']   = [v if v is not None else _zero for v in en_gx]
    out['elem_nodal_gy']   = [v if v is not None else _zero for v in en_gy]
    out['elem_nodal_gmag'] = [np.sqrt(gx**2+gy**2) if gx is not None else _zero
                              for gx, gy in zip(en_gx, en_gy)]
    out['elem_nodal_qx']   = [v if v is not None else _zero for v in en_qx]
    out['elem_nodal_qy']   = [v if v is not None else _zero for v in en_qy]
    out['elem_nodal_qmag'] = [np.sqrt(qx**2+qy**2) if qx is not None else _zero
                              for qx, qy in zip(en_qx, en_qy)]
    out['elem_gauss_map']  = elem_gauss_map_out
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  Main thermal solver entry point
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════
#  Shared: cross-study coupling (thermal_strain / thermoelastic loads)
# ══════════════════════════════════════════════════════════════════════════════

class CoupledFieldSampler:
    """Samples a field (e.g. nodal temperature, nodal strain) from an
    already-solved *parent* study's result at an arbitrary point on the
    single shared simulation-time axis.

    There is only one global time. If the parent study's own time range is
    [t0, t1] and the child study asks for a time outside that range, the
    parent's state is held constant at whichever end is nearest (its
    initial state before t0, its final state after t1) rather than
    extrapolated or treated as zero. Within [t0, t1], values are linearly
    interpolated between the parent's saved snapshots — which may use a
    different dt/save_every than the child.

    A stationary parent result (no time history at all) is treated as a
    constant field for all time, which naturally falls out of the same
    clamp logic when there is only one snapshot.

    Field arrays are looked up by node index, which is valid because every
    study in this app solves against the same shared mesh/node numbering.
    """
    def __init__(self, parent_result):
        is_transient = hasattr(parent_result, 'snapshots') and hasattr(parent_result, 'save_times')
        if is_transient and parent_result.snapshots:
            self._times = list(parent_result.save_times)
            self._snaps = list(parent_result.snapshots)
        else:
            self._times = [0.0]
            self._snaps = [parent_result]

    def sample(self, field_name: str, t: float):
        times, snaps = self._times, self._snaps
        if not snaps:
            return None
        if len(snaps) == 1:
            return getattr(snaps[0], field_name, None)
        if t <= times[0]:
            return getattr(snaps[0], field_name, None)
        if t >= times[-1]:
            return getattr(snaps[-1], field_name, None)
        i = bisect.bisect_right(times, t) - 1
        i = max(0, min(i, len(times)-2))
        t0, t1 = times[i], times[i+1]
        v0 = getattr(snaps[i], field_name, None)
        v1 = getattr(snaps[i+1], field_name, None)
        if v0 is None or v1 is None or t1 <= t0:
            return v0
        w = (t - t0)/(t1 - t0)
        return v0*(1.0-w) + v1*w


def _resolve_coupling_load(study, kind: str, parent_physics: str,
                           study_store, coupled_parents: Optional[dict]):
    """Find the (first, if several) active load of `kind` on `study`, and
    validate its parent study still qualifies (exists, correct physics,
    strictly above `study` in the hierarchy — re-checked here rather than
    trusted from whenever the load was created, since the user may have
    reordered or deleted studies since). Returns (load_dict, sampler) or
    (None, None), warning through `logger` on anything invalid so a silently
    stale coupling load doesn't produce a silently wrong answer."""
    candidates = [ld for ld in getattr(study, 'loads', []) if ld.get('kind') == kind]
    if not candidates:
        return None, None
    if len(candidates) > 1:
        logger.warn(f"Study has {len(candidates)} '{kind}' loads defined; "
                    f"only the first is used.")
    load = candidates[0]
    parent_id = load.get('parent_study_id')
    if study_store is None or not study_store.is_coupling_parent_valid(study, parent_id, parent_physics):
        logger.warn(f"'{kind}' load's parent study (#{parent_id}) is no longer valid "
                    f"(deleted, wrong physics, or no longer above this study in the "
                    f"hierarchy) — coupling term skipped for this solve.")
        return None, None
    parent_result = (coupled_parents or {}).get(parent_id)
    if parent_result is None or not getattr(parent_result, 'success', False):
        logger.warn(f"'{kind}' load's parent study (#{parent_id}) has no solved result "
                    f"available — coupling term skipped for this solve.")
        return None, None
    return load, CoupledFieldSampler(parent_result)


def run_heat_transfer(mesh, study, material_params: dict,
                      gauss: str = 'Enhanced',
                      named_sel_store=None,
                      mat_assign_store=None,
                      mat_store=None,
                      elem_settings_store=None,
                      study_store=None,
                      coupled_parents: Optional[dict] = None) -> 'ThermalResult':
    """
    Stationary heat transfer FEM solver.

    Formulation:
        K_cond · T = F_flux + F_conv  where  K_total = K_cond + K_conv

    Material: thermal conductivity k [W/(m·K)] from mat_assign_store.
    Element settings: thickness t and integration scheme from elem_settings_store
        (planar_state 'Plane Stress' / 'Plane Strain' is accepted but ignored).
    BCs from study:
        kind='temp_bc'   → Dirichlet (prescribed temperature)
        kind='heat_flux' → Neumann (surface heat flux)
        kind='convection'→ Robin (h·T_inf + h·T on boundary)

    A global initial temperature is mandatory (from study.bcs with kind='init_temp').

    Cross-study coupling: a 'thermoelastic' load (set from a Solid Mechanics
    study) is recognised and validated like everywhere else in this app, but
    the thermoelastic heat-generation term is Q = -T0·α·(E/(1-2ν))·d(tr ε)/dt
    — proportional to the STRAIN RATE. A stationary analysis has no time
    axis, so d(tr ε)/dt is identically zero for a genuinely steady-state
    parent, and undefined for a transient one; either way there is no
    well-defined non-zero contribution to add here. The coupling is
    therefore accepted for consistency with the transient solver's load
    kind, and reported in the solve log, but never contributes a heat
    source term. See run_thermal_transient() for the transient case, where
    the term is actually non-zero.
    """
    res = ThermalResult()

    if mesh is None or not getattr(mesh, 'nodes', {}):
        res.message = "No mesh — generate a mesh first."; return res

    nodes = mesh.nodes
    elems = mesh.elements
    if not elems:
        res.message = "Mesh has no elements."; return res

    # ── Detect mesh type ───────────────────────────────────────────────────
    sample     = elems[0]
    nn_s       = len(sample.node_ids)
    etype_s    = str(getattr(sample, 'etype', '')).lower()
    is_1d_mesh = (nn_s in (2, 3) and 'tri' not in etype_s and 'quad' not in etype_s)
    is_beam    = 'beam' in etype_s

    if is_beam:
        res.message = ("Beam element meshes are not supported for heat transfer.\n"
                       "Use truss elements for 1-D heat conduction, or "
                       "triangular/quadrilateral elements for 2-D problems.")
        return res

    # ── Node index map ─────────────────────────────────────────────────────
    node_ids = sorted(nodes.keys())
    nid2idx  = {nid: i for i, nid in enumerate(node_ids)}
    N        = len(node_ids)
    res.node_ids    = node_ids
    res.node_coords = np.array([nodes[nid].coords for nid in node_ids])

    # ── Build NS maps ──────────────────────────────────────────────────────
    ns_node_sets   = {}
    ns_entity_sets = {}
    if named_sel_store is not None:
        ns_node_sets   = _build_ns_node_sets(mesh, named_sel_store)
        ns_entity_sets = _build_ns_entity_sets(named_sel_store)

    # ── Material conductivity assignments ──────────────────────────────────
    mat_ns_ids:    List[int]       = []
    ns_mat_params: Dict[int, dict] = {}
    if mat_assign_store is not None and mat_store is not None:
        for assign in mat_assign_store.all():
            mat = mat_store.by_id(assign.mat_id)
            if mat is None: continue
            k_val = mat.get_si('k')
            if k_val is None:
                ns = named_sel_store.get(assign.ns_id) if named_sel_store else None
                ns_name = ns.name if ns else f"NS#{assign.ns_id}"
                res.message = (f"Material assigned to '{ns_name}' is missing thermal "
                               f"conductivity (k).\nOpen Material → Edit and define k.")
                return res
            ns_mat_params[assign.ns_id] = {'k': k_val}
            if assign.ns_id not in mat_ns_ids:
                mat_ns_ids.append(assign.ns_id)

    # ── Element settings (thickness, integration) ──────────────────────────
    es_ns_ids:    List[int]       = []
    ns_es_fields: Dict[int, dict] = {}
    if elem_settings_store is not None and named_sel_store is not None:
        for entry in elem_settings_store.all():
            # Accept both 2-D surface (dim=2) and 1-D truss (dim=1) entries
            if entry.dim not in (1, 2): continue
            ns_es_fields[entry.ns_id] = entry.fields
            if entry.ns_id not in es_ns_ids:
                es_ns_ids.append(entry.ns_id)

    # ── Per-element material + settings assignment ─────────────────────────
    elem_k:     Dict[int, float] = {}
    elem_t:     Dict[int, float] = {}
    elem_gauss: Dict[int, str]   = {}
    missing_mat_elems: List[int] = []
    missing_es_elems:  List[int] = []

    all_elems = list(range(len(elems)))
    for ei in all_elems:
        elem      = elems[ei]
        if is_1d_mesh:
            elem_nids = elem.node_ids[:2]
        else:
            elem_nids = elem.node_ids[:_th_elem_type(elem)[1]]
        etag = getattr(elem, 'entity_tag', 0)

        # Material (conductivity)
        mat_matches = (_elem_matching_ns_ids_by_entity(etag, ns_entity_sets, mat_ns_ids)
                       if etag else [])
        if not mat_matches:
            mat_matches = _elem_matching_ns_ids(elem_nids, ns_node_sets, mat_ns_ids)
        if not mat_matches:
            missing_mat_elems.append(ei)
        elif len(mat_matches) > 1:
            logger.warn(f"Thermal element {ei}: multiple mat matches; using last.")
            elem_k[ei] = ns_mat_params[mat_matches[-1]]['k']
        else:
            elem_k[ei] = ns_mat_params[mat_matches[0]]['k']

        # Element settings (thickness + integration)
        es_matches = (_elem_matching_ns_ids_by_entity(etag, ns_entity_sets, es_ns_ids)
                      if etag else [])
        if not es_matches:
            es_matches = _elem_matching_ns_ids(elem_nids, ns_node_sets, es_ns_ids)
        if not es_matches:
            missing_es_elems.append(ei)
        else:
            f = ns_es_fields[es_matches[-1] if len(es_matches) > 1 else es_matches[0]]
            # For trusses use area as thickness surrogate; for 2-D elements use thickness
            if is_1d_mesh:
                A_si = _eval_expr_si(f.get('A_expr', ''), f.get('A_unit', 'm²'))
                if not A_si or A_si <= 0:
                    res.message = (f"Truss element {ei}: cross-section area (A) is "
                                   f"missing or zero in Element Settings.")
                    return res
                elem_t[ei]     = A_si
                elem_gauss[ei] = 'Enhanced'   # not used for 1-D
            else:
                t_si = _eval_expr_si(f.get('thickness_expr', ''), f.get('thickness_unit', 'm'))
                _int = f.get('integration')
                if not t_si or t_si <= 0:
                    res.message = (f"Element {ei}: thickness is missing or zero "
                                   f"in Element Settings.")
                    return res
                if not _int:
                    res.message = (f"Element {ei}: integration scheme is missing "
                                   f"in Element Settings.")
                    return res
                elem_t[ei]     = t_si
                elem_gauss[ei] = _int

    if missing_mat_elems:
        res.message = (f"{len(missing_mat_elems)} element(s) have no thermal conductivity "
                       f"assignment (first few: {missing_mat_elems[:5]}).\n"
                       "Assign a material with conductivity k to every surface/curve "
                       "in the mesh.")
        return res

    if missing_es_elems:
        res.message = (f"{len(missing_es_elems)} element(s) have no element-settings "
                       f"assignment (first few: {missing_es_elems[:5]}).\n"
                       "Assign element settings (thickness / area) to every named selection.")
        return res

    # ── Check for mandatory global initial temperature ─────────────────────
    init_bc = next((bc for bc in study.bcs if bc.get('kind') == 'init_temp'), None)
    if init_bc is None:
        res.message = ("No global initial temperature defined.\n"
                       "Add a 'Global Initial Temperature' BC in the Physics panel.")
        return res
    T_global = _eval_expr_si(init_bc.get('T_expr', '0'), init_bc.get('T_unit', 'K'))
    if T_global is None: T_global = 0.0

    # ── Assemble global conductivity matrix ───────────────────────────────
    K_sp = lil_matrix((N, N), dtype=float)

    for ei in all_elems:
        elem = elems[ei]
        k_e  = elem_k[ei]
        t_e  = elem_t[ei]
        g_e  = elem_gauss.get(ei, gauss)

        if is_1d_mesh:
            # 1-D truss: K_e = k*A/L * [[1,-1],[-1,1]]
            nids = elem.node_ids[:2]
            if len(nids) < 2: continue
            n1, n2 = nids[0], nids[1]
            if n1 not in nid2idx or n2 not in nid2idx: continue
            coords = np.array([nodes[n1].coords, nodes[n2].coords], dtype=float)
            th_elem = ThermalTruss1D()
            Ke = th_elem.Ke(coords, k_e, t_e)   # t_e = area for truss
            ia, ib = nid2idx[n1], nid2idx[n2]
            K_sp[ia, ia] += Ke[0,0]; K_sp[ia, ib] += Ke[0,1]
            K_sp[ib, ia] += Ke[1,0]; K_sp[ib, ib] += Ke[1,1]
        else:
            th_elem_obj, nn_e, is_q_e, eorder_e = _th_elem_type(elem)
            nids = elem.node_ids[:nn_e]
            if len(nids) < nn_e: continue
            coords = np.array([nodes[n].coords for n in nids], dtype=float)
            Ke = th_elem_obj.Ke(coords, k_e, t_e, g_e)
            idxs = [nid2idx[n] for n in nids]
            for a, da in enumerate(idxs):
                for b, db in enumerate(idxs):
                    K_sp[da, db] += Ke[a, b]

    # ── Cross-study coupling: thermoelastic load (from a Solid Mechanics parent) ──
    # See the docstring above: this is a strain-RATE term, which is exactly
    # zero for a stationary (steady-state) analysis. Resolved here only to
    # validate the link and inform the user — it never adds to F.
    thermoelastic_load, _thermoelastic_sampler = _resolve_coupling_load(
        study, 'thermoelastic', 'Solid Mechanics', study_store, coupled_parents)
    if thermoelastic_load is not None:
        logger.info(
            "[Thermal] 'thermoelastic' coupling is linked but contributes no heat "
            "source: Q ∝ d(strain)/dt vanishes identically in a stationary "
            "(steady-state) analysis, which has no time axis. Use a Transient "
            "Heat Transfer study if you need the actual thermoelastic heat "
            "generation term.")

    # ── Apply thermal BCs and loads ────────────────────────────────────────
    node_thk = _th_nodal_thickness(
        elems, elem_t,
        lambda e: e.node_ids[:2] if is_1d_mesh else e.node_ids[:_th_elem_type(e)[1]])
    T_obj, P_vec, K_conv = _th_apply_bcs_and_loads(
        study, named_sel_store, mesh, nid2idx, N, T_global, node_thk)

    # Add convection stiffness
    K_total = (K_sp + K_conv).tocsc()

    # Check prescribed temperatures
    n_presc = int(np.sum([t is not None for t in T_obj]))
    if n_presc == 0:
        res.message = ("No Prescribed Temperature BC applied — model has no Dirichlet boundary.\n"
                       "Add at least one 'Prescribed Temperature' BC to a Physical group\n"
                       "(e.g. a fixed-temperature surface or point).")
        return res

    logger.info(f"[Thermal] N={N} nodes, prescribed={n_presc}, free={N-n_presc}")

    # ── Solve K·T = F ──────────────────────────────────────────────────────
    T_full, F_full, _known_mask_th, ok, meth = _sparse_solve(K_total, T_obj, P_vec)
    if not ok:
        res.message = f"Thermal solver failed: {meth}"; return res

    res.success = True; res.method = meth
    res.T = T_full

    # ── Post-processing: gradients and heat flux ───────────────────────────
    ne = len(elems)
    gf = _compute_thermal_gradflux(T_full, mesh, nodes, node_ids, nid2idx, N,
                                   is_1d_mesh, elem_k, elem_t, elem_gauss,
                                   default_gauss=gauss)
    for key, val in gf.items():
        setattr(res, key, val)

    res.message = (
        f"Solved ✓  |  {N} nodes · {ne} elements · method: {meth}\n"
        f"  T_min = {T_full.min():.6g}   T_max = {T_full.max():.6g}")
    return res

# ══════════════════════════════════════════════════════════════════════════════
#  MASS MATRIX METHODS — added to element classes via monkey-patching
#  (keeps the element class definitions unmodified for the stationary solver)
#
#  All methods follow the validated formulations from transient_validation.py:
#    • Consistent mass = ∫ρ N^T N dV  (via same Gauss points as stiffness)
#    • HRZ lumped mass = diagonal scaling to preserve element mass
#      (mandatory for T6/Q8/QuadQuadratic where consistent mass has negative
#       corner entries that make the assembled matrix indefinite)
# ══════════════════════════════════════════════════════════════════════════════

# ── Shape function interpolation helpers ─────────────────────────────────────

def _tri3_N(xi, eta):
    return np.array([1-xi-eta, xi, eta])

def _tri6_N(xi, eta):
    z = 1-xi-eta
    return np.array([z*(2*z-1), xi*(2*xi-1), eta*(2*eta-1),
                     4*xi*z, 4*xi*eta, 4*eta*z])

def _q4_N(xi, eta):
    return 0.25*np.array([(1-xi)*(1-eta),(1+xi)*(1-eta),
                           (1+xi)*(1+eta),(1-xi)*(1+eta)])

def _q8_N(xi, eta):
    return np.array([
        0.25*(1-xi)*(1-eta)*(-xi-eta-1),
        0.25*(1+xi)*(1-eta)*( xi-eta-1),
        0.25*(1+xi)*(1+eta)*( xi+eta-1),
        0.25*(1-xi)*(1+eta)*(-xi+eta-1),
        0.5*(1-xi**2)*(1-eta),
        0.5*(1+xi)*(1-eta**2),
        0.5*(1-xi**2)*(1+eta),
        0.5*(1-xi)*(1-eta**2),
    ])

# ── 2-D mechanical mass matrices ─────────────────────────────────────────────

def _me_tri3(nodes, rho, t):
    """6×6 consistent mass for T3."""
    x = nodes[:,0]; y = nodes[:,1]
    Ae = 0.5*abs((x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]))
    c = rho*t*Ae/12
    return c*np.array([[2,0,1,0,1,0],[0,2,0,1,0,1],
                        [1,0,2,0,1,0],[0,1,0,2,0,1],
                        [1,0,1,0,2,0],[0,1,0,1,0,2]], float)

def _me_tri3_lumped(nodes, rho, t):
    """6×6 HRZ lumped mass for T3 — diagonal, equal shares."""
    x = nodes[:,0]; y = nodes[:,1]
    Ae = 0.5*abs((x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]))
    m_e = rho * t * Ae
    # m_e/3 on EACH DOF (x and y separately): per direction the diagonal must
    # sum to the full element mass (previously m_e/6 -> only half the mass).
    return np.diag(np.full(6, m_e / 3.0))

def _me_tri6(nodes, rho, t, lumped=True):
    """12x12 mass for T6. lumped=True -> HRZ diagonal; lumped=False -> consistent.
    (The consistent T6 matrix is positive definite; HRZ is optional, not required.)
    Uses the exact 6-point (degree-4) rule: N^T N is quartic, so the 4-point
    degree-3 rule used for stiffness is not exact for the consistent mass."""
    a, b = 0.445948490915965, 0.091576213509771
    gp = np.array([[a,a],[1-2*a,a],[a,1-2*a],[b,b],[1-2*b,b],[b,1-2*b]])
    gw = np.array([0.223381589678011]*3 + [0.109951743655322]*3)
    M = np.zeros((12,12))
    for (xi,eta),w in zip(gp,gw):
        dxi  = np.array([1-4*(1-xi-eta),4*xi-1,0.,4-4*eta-8*xi,4*eta,-4*eta])
        deta = np.array([1-4*(1-xi-eta),0.,4*eta-1,-4*xi,4*xi,4-4*xi-8*eta])
        J = np.zeros((2,2))
        for i in range(6): J[0]+=dxi[i]*nodes[i]; J[1]+=deta[i]*nodes[i]
        N = _tri6_N(xi,eta)
        Nf = np.zeros((2,12))
        for i in range(6): Nf[0,2*i]=N[i]; Nf[1,2*i+1]=N[i]
        M += 0.5*w*rho*t*abs(np.linalg.det(J))*(Nf.T@Nf)
    if not lumped:
        return M
    # HRZ: per-direction diagonal must sum to the element mass m_e.
    # diag.sum() spans BOTH x and y DOFs (= 2*m_e), so use the x-DOFs only.
    x0,y0=nodes[0]; x1,y1=nodes[1]; x2,y2=nodes[2]
    Ae = 0.5*abs((x1-x0)*(y2-y0)-(x2-x0)*(y1-y0))
    m_e = rho*t*Ae
    diag = np.diag(M); s = diag[0::2].sum()
    if s > 0: return np.diag(diag*(m_e/s))
    return np.diag(np.full(12, m_e/6))

def _me_q4(nodes, rho, t):
    """8×8 consistent mass for Q4."""
    s = 1/math.sqrt(3)
    gp = [(-s,-s),(s,-s),(s,s),(-s,s)]
    M = np.zeros((8,8))
    for xi,eta in gp:
        dxi  = 0.25*np.array([eta-1,1-eta,1+eta,-1-eta])
        deta = 0.25*np.array([xi-1,-xi-1,xi+1,-xi+1])
        J = np.zeros((2,2))
        for i in range(4): J[0]+=dxi[i]*nodes[i]; J[1]+=deta[i]*nodes[i]
        N = _q4_N(xi,eta)
        Nf = np.zeros((2,8))
        for i in range(4): Nf[0,2*i]=N[i]; Nf[1,2*i+1]=N[i]
        M += rho*t*abs(np.linalg.det(J))*(Nf.T@Nf)
    return M

def _me_q4_lumped(nodes, rho, t):
    """8×8 HRZ lumped mass for Q4 — row-sum scaling of the consistent matrix."""
    M_c = _me_q4(nodes, rho, t)
    diag = np.diag(M_c)
    s = diag[0::2].sum()   # x-DOFs only: per-direction diagonal must sum to m_e
    # Total element mass for scaling
    s_ref = 1/math.sqrt(3)
    gp = [(-s_ref,-s_ref),(s_ref,-s_ref),(s_ref,s_ref),(-s_ref,s_ref)]
    m_e = 0.
    for xi, eta in gp:
        dxi  = 0.25*np.array([eta-1,1-eta,1+eta,-1-eta])
        deta = 0.25*np.array([xi-1,-xi-1,xi+1,-xi+1])
        J = np.zeros((2,2))
        for i in range(4): J[0]+=dxi[i]*nodes[i]; J[1]+=deta[i]*nodes[i]
        m_e += rho*t*abs(np.linalg.det(J))
    if s > 0: return np.diag(diag*(m_e/s))
    return np.diag(np.full(8, m_e/4))

def _me_q8(nodes, rho, t, lumped=True):
    """16×16 mass for Q8. lumped=True -> HRZ diagonal; lumped=False -> consistent
    (positive definite despite negative corner-node diagonal entries)."""
    s15 = math.sqrt(3/5)
    gp_1d = [(-s15,5/9),(0,8/9),(s15,5/9)]
    gp = [(xi,eta,wx*we) for xi,wx in gp_1d for eta,we in gp_1d]

    def _q8dN(xi,eta):
        xs=np.array([-1.,1.,1.,-1.]); es=np.array([-1.,-1.,1.,1.])
        dx=np.zeros(8); dy=np.zeros(8)
        for k in range(4):
            dx[k]=xs[k]*(1+es[k]*eta)*(2*xs[k]*xi+es[k]*eta)/4.
            dy[k]=es[k]*(1+xs[k]*xi)*(xs[k]*xi+2*es[k]*eta)/4.
        dx[4]=-xi*(1-eta);      dy[4]=-0.5*(1-xi**2)
        dx[5]=0.5*(1-eta**2);   dy[5]=-eta*(1+xi)
        dx[6]=-xi*(1+eta);      dy[6]=0.5*(1-xi**2)
        dx[7]=-0.5*(1-eta**2);  dy[7]=-eta*(1-xi)
        return dx,dy

    M = np.zeros((16,16))
    for xi,eta,w in gp:
        dx,dy = _q8dN(xi,eta)
        J = np.zeros((2,2))
        for i in range(8): J[0]+=dx[i]*nodes[i]; J[1]+=dy[i]*nodes[i]
        N = _q8_N(xi,eta)
        Nf = np.zeros((2,16))
        for i in range(8): Nf[0,2*i]=N[i]; Nf[1,2*i+1]=N[i]
        M += w*rho*t*abs(np.linalg.det(J))*(Nf.T@Nf)
    if not lumped:
        return M
    # HRZ
    m_e = 0.
    for xi,eta,w in gp:
        dx,dy = _q8dN(xi,eta)
        J = np.zeros((2,2))
        for i in range(8): J[0]+=dx[i]*nodes[i]; J[1]+=dy[i]*nodes[i]
        m_e += w*rho*t*abs(np.linalg.det(J))
    # diag.sum() spans BOTH x and y DOFs (= 2*m_e) -> use x-DOFs only so the
    # per-direction diagonal sums to the element mass m_e.
    diag = np.diag(M); s = diag[0::2].sum()
    if s > 0: return np.diag(diag*(m_e/s))
    return np.diag(np.full(16, m_e/8))

# ── 1D mechanical mass matrices ───────────────────────────────────────────────

def _me_truss_linear(coords, rho, A):
    """4×4 consistent mass for TrussLinear1D  [ux1,uy1,ux2,uy2]."""
    L = _elem_length(coords[0], coords[1])
    c = rho*A*L/6
    return c*np.array([[2,0,1,0],[0,2,0,1],[1,0,2,0],[0,1,0,2]], float)

def _me_beam_linear(coords, rho, A, I, theory):
    """6×6 consistent mass for BeamLinear1D  [u,v,rz]×2.
    Theory-independent in the mass (both E-B and Timoshenko use the same mass
    for linear elements — see derivation doc §6-7)."""
    L = _elem_length(coords[0], coords[1])
    M = np.zeros((6,6))
    # Axial: rows/cols 0,3
    ax = rho*A*L/6
    M[0,0]=M[3,3]=2*ax; M[0,3]=M[3,0]=ax
    # Transverse: rows/cols 1,4  (same for both theories — linear Lagrange for Timo,
    # Hermite cubic for E-B; for E-B the standard consistent result is well-known)
    if theory == 'Timoshenko':
        # Independent linear v and θ — fully decoupled
        cA = rho*A*L/6; cI = rho*I*L/6
        M[1,1]=M[4,4]=2*cA; M[1,4]=M[4,1]=cA    # transverse
        M[2,2]=M[5,5]=2*cI; M[2,5]=M[5,2]=cI    # rotation
    else:
        # Euler-Bernoulli — Hermite consistent mass
        c = rho*A*L/420
        # translational (Hermite cubics)
        M[1,1]=156*c;    M[1,2]=22*L*c;    M[1,4]=54*c;    M[1,5]=-13*L*c
        M[2,1]=22*L*c;   M[2,2]=4*L**2*c;  M[2,4]=13*L*c;  M[2,5]=-3*L**2*c
        M[4,1]=54*c;     M[4,2]=13*L*c;    M[4,4]=156*c;   M[4,5]=-22*L*c
        M[5,1]=-13*L*c;  M[5,2]=-3*L**2*c; M[5,4]=-22*L*c; M[5,5]=4*L**2*c
        # rotary inertia
        r = rho*I/(30*L)
        M[1,1]+=36*r;  M[1,2]+=3*L*r;   M[1,4]+=-36*r;  M[1,5]+=3*L*r
        M[2,1]+=3*L*r; M[2,2]+=4*L**2*r;M[2,4]+=-3*L*r; M[2,5]+=-L**2*r
        M[4,1]+=-36*r; M[4,2]+=-3*L*r;  M[4,4]+=36*r;   M[4,5]+=-3*L*r
        M[5,1]+=3*L*r; M[5,2]+=-L**2*r; M[5,4]+=-3*L*r; M[5,5]+=4*L**2*r
    return M

def _me_beam_quadratic(coords, rho, A, I, theory):
    """9×9 consistent mass for BeamQuadratic1D  [u,v,rz]×3.
    Uses 5-pt Gauss with quadratic Lagrange shape functions per block.
    DOF order: [end1, end2, mid] within each of u/v/rz blocks."""
    c1,c2 = coords[0],coords[1]
    L = _elem_length(c1,c2)
    # 5-pt Gauss on [0,L]
    xi5 = np.array([0.046910077,0.230765346,0.5,0.769234654,0.953089923])*L
    w5  = np.array([0.118463443,0.239314335,0.284444444,0.239314335,0.118463443])*L

    def Nlag3(x):
        """Quad Lagrange, nodes: end1(0), end2(L), mid(L/2)."""
        return np.array([2*x**2/L**2-3*x/L+1, 2*x**2/L**2-x/L, 4*x/L-4*x**2/L**2])

    M = np.zeros((9,9))
    U_DOFS=[0,3,6]; V_DOFS=[1,4,7]; T_DOFS=[2,5,8]
    for x,w in zip(xi5,w5):
        Nu = Nt = Nv = Nlag3(x)
        for a,ia in enumerate(U_DOFS):
            for b,ib in enumerate(U_DOFS):
                M[ia,ib]+=w*rho*A*Nu[a]*Nu[b]
        for a,ia in enumerate(V_DOFS):
            for b,ib in enumerate(V_DOFS):
                M[ia,ib]+=w*rho*A*Nv[a]*Nv[b]
        for a,ia in enumerate(T_DOFS):
            for b,ib in enumerate(T_DOFS):
                M[ia,ib]+=w*rho*I*Nt[a]*Nt[b]
    return M

# ── Thermal (scalar) mass / capacity matrices ─────────────────────────────────

def _ce_truss_1d(coords, rho, cp, A):
    """2×2 consistent heat-capacity matrix for ThermalTruss1D."""
    L = _elem_length(coords[0], coords[1])
    c = rho*cp*A*L/6
    return c*np.array([[2.,1.],[1.,2.]])

def _ce_tri3(nodes, rho, cp, t):
    """3×3 consistent heat-capacity for T3."""
    x=nodes[:,0]; y=nodes[:,1]
    Ae=0.5*abs((x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]))
    return rho*cp*t*Ae/12*np.array([[2,1,1],[1,2,1],[1,1,2]], float)

def _ce_tri6_hrz(nodes, rho, cp, t):
    """6×6 HRZ heat-capacity for T6."""
    gp = np.array([[1/3,1/3],[3/5,1/5],[1/5,3/5],[1/5,1/5]])
    gw = np.array([-27/48,25/48,25/48,25/48])
    C = np.zeros((6,6))
    for (xi,eta),w in zip(gp,gw):
        dxi  = np.array([1-4*(1-xi-eta),4*xi-1,0.,4-4*eta-8*xi,4*eta,-4*eta])
        deta = np.array([1-4*(1-xi-eta),0.,4*eta-1,-4*xi,4*xi,4-4*xi-8*eta])
        J = np.zeros((2,2))
        for i in range(6): J[0]+=dxi[i]*nodes[i]; J[1]+=deta[i]*nodes[i]
        N = _tri6_N(xi,eta)
        C += 0.5*w*rho*cp*t*abs(np.linalg.det(J))*np.outer(N,N)
    x0,y0=nodes[0]; x1,y1=nodes[1]; x2,y2=nodes[2]
    Ae=0.5*abs((x1-x0)*(y2-y0)-(x2-x0)*(y1-y0))
    m_e=rho*cp*t*Ae; diag=np.diag(C); s=diag.sum()
    return np.diag(diag*(m_e/s)) if s>0 else np.diag(np.full(6,m_e/6))

def _ce_q4(nodes, rho, cp, t):
    """4×4 consistent heat-capacity for Q4."""
    s=1/math.sqrt(3); gp=[(-s,-s),(s,-s),(s,s),(-s,s)]
    C=np.zeros((4,4))
    for xi,eta in gp:
        dxi  = 0.25*np.array([eta-1,1-eta,1+eta,-1-eta])
        deta = 0.25*np.array([xi-1,-xi-1,xi+1,-xi+1])
        J=np.zeros((2,2))
        for i in range(4): J[0]+=dxi[i]*nodes[i]; J[1]+=deta[i]*nodes[i]
        N=_q4_N(xi,eta)
        C+=rho*cp*t*abs(np.linalg.det(J))*np.outer(N,N)
    return C

def _ce_q8_hrz(nodes, rho, cp, t):
    """8×8 HRZ heat-capacity for Q8."""
    s15=math.sqrt(3/5)
    gp_1d=[(-s15,5/9),(0,8/9),(s15,5/9)]
    gp=[(xi,eta,wx*we) for xi,wx in gp_1d for eta,we in gp_1d]

    def _q8dN(xi,eta):
        xs=np.array([-1.,1.,1.,-1.]); es=np.array([-1.,-1.,1.,1.])
        dx=np.zeros(8); dy=np.zeros(8)
        for k in range(4):
            dx[k]=xs[k]*(1+es[k]*eta)*(2*xs[k]*xi+es[k]*eta)/4.
            dy[k]=es[k]*(1+xs[k]*xi)*(xs[k]*xi+2*es[k]*eta)/4.
        dx[4]=-xi*(1-eta);      dy[4]=-0.5*(1-xi**2)
        dx[5]=0.5*(1-eta**2);   dy[5]=-eta*(1+xi)
        dx[6]=-xi*(1+eta);      dy[6]=0.5*(1-xi**2)
        dx[7]=-0.5*(1-eta**2);  dy[7]=-eta*(1-xi)
        return dx,dy

    C=np.zeros((8,8)); m_e=0.
    for xi,eta,w in gp:
        dx,dy=_q8dN(xi,eta); J=np.zeros((2,2))
        for i in range(8): J[0]+=dx[i]*nodes[i]; J[1]+=dy[i]*nodes[i]
        dJ=abs(np.linalg.det(J))
        N=_q8_N(xi,eta)
        C+=w*rho*cp*t*dJ*np.outer(N,N)
        m_e+=w*rho*cp*t*dJ
    diag=np.diag(C); s=diag.sum()
    return np.diag(diag*(m_e/s)) if s>0 else np.diag(np.full(8,m_e/8))


# ══════════════════════════════════════════════════════════════════════════════
#  TIME-FUNCTION EVALUATOR
# ══════════════════════════════════════════════════════════════════════════════

def _eval_amp(amp_expr: str, t: float) -> float:
    """Evaluate an amplitude expression amp(t) at time t.
    Supports: constants, t, sin/cos/exp/abs, pi, arithmetic.
    Returns 1.0 on parse error (safe fallback = constant amplitude)."""
    if not amp_expr or amp_expr.strip() in ('1', '1.0', ''):
        return 1.0
    try:
        return float(eval(amp_expr,   # noqa: S307
                          {"__builtins__": {}},
                          {"t": t, "sin": math.sin, "cos": math.cos,
                           "exp": math.exp, "abs": abs, "sqrt": math.sqrt,
                           "pi": math.pi, "e": math.e, "log": math.log,
                           "tan": math.tan, "tanh": math.tanh}))
    except Exception:
        return 1.0

def _time_active(entry: dict, t: float) -> bool:
    """Return True if load/BC is active at time t based on t_start/t_end."""
    try:
        ts = float(entry.get('t_start', 0) or 0)
        te_raw = entry.get('t_end', 'inf') or 'inf'
        te = math.inf if str(te_raw).strip().lower() in ('inf','infinity','') else float(te_raw)
        return ts <= t <= te
    except Exception:
        return True


# ══════════════════════════════════════════════════════════════════════════════
#  NEWMARK-β INTEGRATOR
# ══════════════════════════════════════════════════════════════════════════════

def _newmark_step(Keff_factor, M, K, C_damp, F_new, u, v, a,
                  a0, a1, a2, a3, a4, a5):
    """One Newmark-β predictor-corrector step.
    Keff_factor: callable that solves Keff @ x = rhs  (pre-factorised).
    Returns (u_new, v_new, a_new) for the free DOFs."""
    rhs = F_new + M@(a0*u + a2*v + a3*a) + C_damp@(a1*u + a4*v + a5*a)
    u_new = Keff_factor(rhs)
    a_new = a0*(u_new - u) - a2*v - a3*a
    v_new = v + (a/a1*(1-a1*a5) + a_new/a1*a1*a5)   # standard corrector
    # simpler form: v_new = v + dt*((1-gamma)*a + gamma*a_new)
    return u_new, v_new, a_new


# ══════════════════════════════════════════════════════════════════════════════
#  TransientResult  (time-series container, mirrors SolverResult interface)
# ══════════════════════════════════════════════════════════════════════════════

class TransientResult:
    """Holds the result of a transient solid or thermal run.

    Attributes
    ----------
    success        : bool
    message        : str
    kind           : 'transient_solid' | 'transient_thermal'
    save_times     : list[float]   — times at which fields were saved
    snapshots      : list[SolverResult | ThermalResult]
                      one entry per saved time step
    node_ids       : list[int]     — same for all snapshots
    node_coords    : np.ndarray
    """
    def __init__(self):
        self.success     = False
        self.message     = ""
        self.kind        = "transient_solid"
        self.save_times  = []
        self.snapshots   = []
        self.node_ids    = []
        self.node_coords = None

    # Proxy the last snapshot's arrays for postproc compatibility
    def __getattr__(self, name):
        if name.startswith('_') or name in ('success','message','kind',
                                             'save_times','snapshots',
                                             'node_ids','node_coords'):
            raise AttributeError(name)
        if self.snapshots:
            return getattr(self.snapshots[-1], name)
        raise AttributeError(name)


# ══════════════════════════════════════════════════════════════════════════════
#  run_solid_transient
# ══════════════════════════════════════════════════════════════════════════════

def run_solid_transient(mesh, study, material_params: dict,
                        named_sel_store=None,
                        mat_assign_store=None,
                        mat_store=None,
                        elem_settings_store=None,
                        progress_callback=None,
                        element_type: str = None,
                        study_store=None,
                        coupled_parents: Optional[dict] = None) -> TransientResult:
    """
    Assemble and time-integrate 2-D structural dynamics with Newmark-β.

    Supports all validated element types:
      1D: Truss (linear), Beam linear/quadratic × E-B/Timoshenko
      2D: T3, T6, Q4, Q8

    Time settings and Newmark parameters are read from study.ics (kind='time_settings').
    BCs and loads support amp_expr(t) amplitude modulation and [t_start, t_end] windows.

    Parameters
    ----------
    element_type : str, optional
        'Truss' or 'Beam'. If not provided, will be inferred from mesh element type string.
    """

    res = TransientResult()
    res.kind = 'transient_solid'

    # ── Read time settings ────────────────────────────────────────────────
    ts_cfg = next((ic for ic in getattr(study, 'ics', [])
                   if ic.get('kind') == 'time_settings'), None)
    if ts_cfg is None:
        res.message = ("No time settings found for this study.\n"
                       "Go to Physics → Study → Time Settings and click Apply.")
        return res

    def _ts(key, unit_key, default):
        v = _eval_expr_si(ts_cfg.get(key, ''), ts_cfg.get(unit_key, 's'))
        return v if v is not None else default

    t_start    = _ts('t_start',   't_start_unit', 0.0)
    t_end      = _ts('t_end',     't_end_unit',   1.0)
    dt         = _ts('dt',        'dt_unit',       0.01)
    save_every = _ts('save_every', 'save_unit',    0.1)
    def _tsp(key, default):
        """Like _ts() but for dimensionless fields (Newmark/Rayleigh params)
        that may be a plain number or a parameter name/expression."""
        v = _eval_expr_si(str(ts_cfg.get(key, default)), '')
        return v if v is not None else default

    beta       = _tsp('newmark_beta',  0.25)
    gamma      = _tsp('newmark_gamma', 0.50)
    ray_alpha  = _tsp('rayleigh_alpha', 0.0)
    ray_beta   = _tsp('rayleigh_beta', 0.0)
    mass_form  = ts_cfg.get('mass_form', 'Consistent')

    if dt <= 0 or t_end <= t_start:
        res.message = f"Invalid time settings: t∈[{t_start},{t_end}], dt={dt}"
        return res

    n_steps = int(round((t_end - t_start) / dt))
    save_dt = max(dt, save_every)
    next_save = t_start + save_dt

    # ── Reuse stationary stiffness assembly ───────────────────────────────
    if mesh is None or not getattr(mesh, 'elements', None):
        res.message = "No mesh."
        return res

    sample  = mesh.elements[0]
    nn_s    = len(sample.node_ids)
    etype_s = str(getattr(sample, 'etype', '')).lower()
    is_1d   = (nn_s in (2, 3) and 'tri' not in etype_s and 'quad' not in etype_s)

    # Determine element type (beam/truss) and DOF per node
    if element_type:
        is_beam = (element_type == "Beam")
    else:
        # Fallback: heuristic detection — only meaningful within the 1D
        # (truss/beam) family. A linear 3-node continuum triangle (Tri3)
        # also has nn_s==3, so the raw "nn_s == 3" check must never apply
        # outside is_1d, or a Tri3 mesh gets misclassified as a beam and
        # assembled with dpn=3 instead of 2 — corrupting dof_ids sizing
        # (and any per-element vector built from B_matrix/shape_functions,
        # e.g. the thermal_strain coupling load below).
        is_beam = is_1d and ('beam' in etype_s or nn_s == 3)
    eorder  = 2 if nn_s == 3 else 1
    dpn     = 3 if is_beam else 2

    if DEBUG:
        print(f"[DEBUG] run_solid_transient: is_beam={is_beam}, dpn={dpn}, eorder={eorder}")
        print(f"[DEBUG] element_type={element_type}, is_1d={is_1d}")

    nodes   = mesh.nodes
    node_ids = sorted(nodes.keys())
    nid2idx = {nid: i for i, nid in enumerate(node_ids)}
    N       = len(node_ids)
    ndof    = dpn * N
    res.node_ids = node_ids
    res.node_coords = np.array([nodes[nid].coords for nid in node_ids])

    # ── NS lookup helpers ──────────────────────────────────────────────────
    ns_node_sets   = _build_ns_node_sets(mesh, named_sel_store) if named_sel_store else {}
    ns_entity_sets = _build_ns_entity_sets(named_sel_store) if named_sel_store else {}

    if DEBUG:
        print("[DEBUG] study.loads =", study.loads)
        for load in study.loads:
            ns_id = load.get('ns_id')
            print(f"[DEBUG] load ns_id={ns_id}, nodes in NS = {ns_node_sets.get(ns_id, set())}")

    # ── Material + element settings lookup ───────────────────────────────
    mat_ns_ids: List[int] = []
    ns_mat_params: Dict[int, dict] = {}
    if mat_assign_store and mat_store:
        for assign in mat_assign_store.all():
            mat = mat_store.by_id(assign.mat_id)
            if mat is None:
                continue
            E = mat.get_si("E")
            nu = mat.get_si("nu")
            rho_m = mat.get_si("rho")
            alpha_m = mat.get_si("alpha")
            if E is None or nu is None:
                res.message = f"Material missing E or ν for NS#{assign.ns_id}"
                return res
            p = {"E": E, "nu": nu}
            if rho_m is not None:
                p["rho"] = rho_m
            if alpha_m is not None:
                p["alpha"] = alpha_m
            ns_mat_params[assign.ns_id] = p
            mat_ns_ids.append(assign.ns_id)

    es_ns_ids: List[int] = []
    ns_es_fields: Dict[int, dict] = {}
    if elem_settings_store and named_sel_store:
        for entry in elem_settings_store.all():
            if entry.dim != 1:
                continue
            ns_es_fields[entry.ns_id] = entry.fields
            es_ns_ids.append(entry.ns_id)

    def _get_mat(ns_id):
        return ns_mat_params.get(ns_id, material_params)

    # ── Assemble global K and M ───────────────────────────────────────────
    # Global K and M are assembled sparse: element matrices are collected as
    # (row, col, value) triplets and summed into CSR by _to_csr() after the loop.
    _kr, _kc, _kv = [], [], []
    _mr, _mc, _mv = [], [], []

    # thermal_strain coupling is only implemented for 2D continuum elements
    # (Tri3/Tri6/Quad4/Quad8) — populated inside that branch below if
    # applicable. Declared here so _build_F's closure always finds them,
    # including for the 1D (truss/beam) path where it stays empty/None.
    thermal_load_elems: List[tuple] = []
    thermal_sampler = None
    T_ref = 293.15

    if is_1d:
        if any(ld.get('kind') == 'thermal_strain' for ld in study.loads):
            logger.warn("thermal_strain coupling is only supported for 2D continuum "
                       "elements (Tri/Quad) — ignored for this 1D (truss/beam) study.")
        if is_beam and eorder == 2:
            elem_obj = BeamQuadratic1D()
        elif is_beam:
            elem_obj = BeamLinear1D()
        else:
            elem_obj = TrussLinear1D()

        all_ns_ids = sorted(set(mat_ns_ids) | set(es_ns_ids))
        for elem in mesh.elements:
            nids = [int(x) for x in elem.node_ids]
            if any(nid not in nid2idx for nid in nids):
                continue
            idxs = [nid2idx[nid] for nid in nids]
            coords_e = np.array([nodes[nid].coords for nid in nids])
            dof_ids = [dpn * i + d for i in idxs for d in range(dpn)]

            ns_ids = _elem_matching_ns_ids(nids, ns_node_sets, all_ns_ids)
            if not ns_ids:
                continue
            ns_id = ns_ids[0]
            mp = _get_mat(ns_id)
            E  = mp.get('E',  210e9)
            nu = mp.get('nu', 0.3)
            rho = mp.get('rho')
            if rho is None:
                res.message = (
                    f"Material assigned to NS#{ns_id} has no density (ρ) defined.\n"
                    "Transient analysis requires density. Add ρ in Material → Modeling.")
                return res
            esf = ns_es_fields.get(ns_id, {})
            A_si = _eval_expr_si(esf.get('A_expr', ''), esf.get('A_unit', 'm²'))
            if not A_si or A_si <= 0:
                res.message = (
                    f"Element settings for NS#{ns_id} have no valid cross-section area (A).\n"
                    "Assign element settings before running transient analysis.")
                return res
            Iz_si = _eval_expr_si(esf.get('Iz_expr', '8.33e-10'), esf.get('Iz_unit', 'm⁴')) or 8.33e-10
            theory = esf.get('theory', 'Euler-Bernoulli') or 'Euler-Bernoulli'

            if is_beam and eorder == 2:
                Ke = elem_obj.Ke_AI(coords_e, E, nu, A_si, Iz_si, theory)
                Me = _me_beam_quadratic(coords_e, rho, A_si, Iz_si, theory)
                # <<< FIX: Rotate mass matrix to global coordinates
                c1, c2 = coords_e[0], coords_e[1]
                L = _elem_length(c1, c2)
                if L > 1e-30:
                    c, s = _elem_cs(c1, c2)
                    R = BeamQuadratic1D.rotation_matrix(c, s)
                    Me = R.T @ Me @ R
            elif is_beam:
                Ke = elem_obj.Ke_AI(coords_e, E, nu, A_si, Iz_si, theory)
                Me = _me_beam_linear(coords_e, rho, A_si, Iz_si, theory)
                # <<< FIX: Rotate mass matrix
                c1, c2 = coords_e[0], coords_e[1]
                L = _elem_length(c1, c2)
                if L > 1e-30:
                    c, s = _elem_cs(c1, c2)
                    R = BeamLinear1D.rotation_matrix(c, s)
                    Me = R.T @ Me @ R
            else:
                Ke = elem_obj.Ke(coords_e, E, area=A_si)
                Me = _me_truss_linear(coords_e, rho, A_si)

            _scatter(_kr, _kc, _kv, dof_ids, Ke)
            _scatter(_mr, _mc, _mv, dof_ids, Me)

    else:
        # 2-D continuum
        is_q = any(k in etype_s for k in ('quad', 'quadrilateral'))
        eorder = 2 if ((is_q and nn_s >= 8) or (not is_q and nn_s >= 6)) else 1
        if is_q and eorder == 2:
            elem_cls = QuadQuadratic()
        elif is_q:
            elem_cls = QuadLinear()
        elif eorder == 2:
            elem_cls = TriQuadratic()
        else:
            elem_cls = TriLinear()

        all_ns_ids = sorted(set(mat_ns_ids))
        ns_ids_2d = [ns.id for ns in named_sel_store.all() if ns.dim == 2] if named_sel_store else []

        # ── Pre-flight: validate material and element-settings coverage ────
        missing_mat_elems = []
        missing_es_elems  = []
        for ei, elem in enumerate(mesh.elements):
            nids = [int(x) for x in elem.node_ids]
            etag = getattr(elem, 'entity_tag', None)
            ns_ids = (_elem_matching_ns_ids_by_entity(etag, ns_entity_sets, ns_ids_2d)
                      if etag else _elem_matching_ns_ids(nids, ns_node_sets, all_ns_ids))
            if not ns_ids or ns_ids[0] not in ns_mat_params:
                missing_mat_elems.append(ei)
            ns_id = ns_ids[0] if ns_ids else None
            esf = (elem_settings_store.get_by_ns(ns_id).fields
                   if (elem_settings_store and ns_id and elem_settings_store.get_by_ns(ns_id)) else {})
            _tsi = _eval_expr_si(esf.get('thickness_expr', ''), esf.get('thickness_unit', 'm'))
            if not _tsi or _tsi <= 0:
                missing_es_elems.append(ei)
        if missing_mat_elems:
            res.message = (
                f"Transient: {len(missing_mat_elems)} elements have no material assignment.\n"
                "Ensure every surface has a material assigned under Material → Assignment.")
            return res
        if missing_es_elems:
            res.message = (
                f"Transient: {len(missing_es_elems)} elements have no thickness defined.\n"
                "Assign element settings (planar state + thickness) in Element Settings.")
            return res

        # ── Cross-study coupling: thermal_strain load (from a Heat Transfer parent) ──
        thermal_load, thermal_sampler = _resolve_coupling_load(
            study, 'thermal_strain', 'Heat Transfer', study_store, coupled_parents)
        if thermal_load is not None:
            T_ref = _eval_expr_si(thermal_load.get('T_ref_expr', '293.15'),
                                  thermal_load.get('T_ref_unit', 'K')) or 293.15
        _m_vec = np.array([1., 1., 0.])         # isotropic thermal eigenstrain direction

        for elem in mesh.elements:
            nids = [int(x) for x in elem.node_ids]
            if any(nid not in nid2idx for nid in nids):
                continue
            idxs = [nid2idx[nid] for nid in nids]
            coords_e = np.array([nodes[nid].coords for nid in nids])
            dof_ids = [dpn * i + d for i in idxs for d in range(dpn)]
            etag = getattr(elem, 'entity_tag', None)

            ns_ids = (_elem_matching_ns_ids_by_entity(etag, ns_entity_sets, ns_ids_2d)
                      if etag else _elem_matching_ns_ids(nids, ns_node_sets, all_ns_ids))
            ns_id = ns_ids[0] if ns_ids else None
            mp = _get_mat(ns_id) if ns_id else material_params
            E   = mp.get('E',  210e9)
            nu  = mp.get('nu', 0.3)
            rho = mp.get('rho')
            if rho is None:
                res.message = (
                    f"Material assigned to NS#{ns_id} has no density (ρ) defined.\n"
                    "Transient analysis requires density. Add ρ in Material → Modeling.")
                return res

            esf = (elem_settings_store.get_by_ns(ns_id).fields
                   if (elem_settings_store and ns_id and elem_settings_store.get_by_ns(ns_id)) else {})
            ps    = esf.get('planar_state', 'Plane Stress')
            t_si  = _eval_expr_si(esf.get('thickness_expr', ''), esf.get('thickness_unit', 'm'))
            if not t_si or t_si <= 0:
                res.message = (
                    f"Element settings for NS#{ns_id} have no valid thickness.\n"
                    "Assign thickness in Element Settings before running transient analysis.")
                return res
            gauss = esf.get('integration', 'Enhanced')

            D  = _D(E, nu, ps)
            Ke = elem_cls.Ke(coords_e, D, t_si, gauss)

            if thermal_sampler is not None and mp.get('alpha') is not None:
                alpha_e = _alpha_inplane(mp['alpha'], nu, ps)   # (1+nu)*alpha for plane strain
                gp, gw = elem_cls.gauss_quadrature(gauss)
                area_factor = 0.5 if not is_q else 1.0   # matches elem_cls.Ke's own convention
                nn_e = len(idxs)
                W_e = np.zeros((len(dof_ids), nn_e))
                for (xi, eta), w in zip(gp, gw):
                    B, dJ = elem_cls.B_matrix(coords_e, xi, eta)
                    N_sf  = elem_cls.shape_functions(xi, eta)
                    contrib = area_factor*w*t_si*alpha_e*(B.T @ D @ _m_vec)*abs(dJ)
                    W_e += np.outer(contrib, N_sf)
                thermal_load_elems.append((dof_ids, idxs, W_e))

            # Mass matrix — consistent vs HRZ lumped, matching mass_form setting
            use_lumped = (mass_form != 'Consistent')
            if is_q and eorder == 2:
                Me = _me_q8(coords_e, rho, t_si, lumped=use_lumped)
            elif is_q:
                Me = _me_q4_lumped(coords_e, rho, t_si) if use_lumped else _me_q4(coords_e, rho, t_si)
            elif eorder == 2:
                Me = _me_tri6(coords_e, rho, t_si, lumped=use_lumped)
            else:
                Me = _me_tri3_lumped(coords_e, rho, t_si) if use_lumped else _me_tri3(coords_e, rho, t_si)

            _scatter(_kr, _kc, _kv, dof_ids, Ke)
            _scatter(_mr, _mc, _mv, dof_ids, Me)

    K_g = _to_csr(_kr, _kc, _kv, ndof)
    M_g = _to_csr(_mr, _mc, _mv, ndof)
    del _kr, _kc, _kv, _mr, _mc, _mv

    if DEBUG:
        # After the assembly loop, before BC/load processing
        print(f"[DEBUG] K_g shape: {K_g.shape}, M_g shape: {M_g.shape}, nnz(K)={K_g.nnz}")
        print(f"[DEBUG] K_g[0:6,0:6]:\n{K_g[0:6,0:6].toarray()}")

    # ── Boundary conditions — TIME-DEPENDENT free/constrained partitioning ──
    # Each entry: (dof_index, base_si_value, bc_dict)
    # base_si_value is the amplitude-independent peak value (ux_expr evaluated).
    # The actual prescribed value at time t is: base_si_value * amp(t).
    #
    # A Dirichlet BC does not just change a right-hand-side value the way a
    # load does — it changes WHICH dofs are even part of the free (solved)
    # system versus the prescribed system, and therefore changes Kf, Mf, Cf,
    # and the factorized effective Newmark matrix Keff themselves. So instead
    # of computing one fixed free/prescribed split up front, the split is now
    # a function of time: _p_set(t) is the set of dof indices with at least
    # one ACTIVE displacement BC at time t. Whenever that set changes between
    # one step and the next, _get_partition() rebuilds (or retrieves from
    # cache) the K/M/C sub-blocks and re-factorizes Keff for the new set, and
    # the main time loop below re-derives a fresh initial acceleration and
    # continues integrating — exactly like restarting the Newmark integrator
    # at that instant, but with continuous position/velocity carried over
    # from the previous segment rather than restarting from rest.
    _bc_presc_list: List[tuple] = []   # (dof_idx, base_val, bc_dict)

    for bc in study.bcs:
        if bc.get('kind') != 'disp':
            continue
        ns_id = bc.get('ns_id')
        nids = ns_node_sets.get(ns_id, set()) if ns_id else set()
        for nid in nids:
            if nid not in nid2idx:
                continue
            i = nid2idx[nid]
            if bc.get('fix_x'):
                base = _eval_expr_si(bc.get('ux_expr', '0'), bc.get('ux_unit', 'm')) or 0.
                _bc_presc_list.append((dpn * i + 0, base, bc))
            if bc.get('fix_y') and dpn >= 2:
                base = _eval_expr_si(bc.get('uy_expr', '0'), bc.get('uy_unit', 'm')) or 0.
                _bc_presc_list.append((dpn * i + 1, base, bc))
            if bc.get('fix_z') and dpn == 3:
                base = _eval_expr_si(bc.get('rz_expr', '0'), bc.get('rz_unit', 'rad')) or 0.
                _bc_presc_list.append((dpn * i + 2, base, bc))

    # Check whether any BC has a non-trivial amp_expr (Phase 3 path)
    _any_time_varying = any(
        bc.get('amp_expr', '1').strip() not in ('1', '1.0', '')
        for _, _, bc in _bc_presc_list)

    def _active_bc_values(t_now: float) -> Dict[int, float]:
        """dof_idx -> prescribed value, for every dof with >=1 currently-
        active displacement BC. If two BCs genuinely overlap on the same
        dof at the same instant, the later one in _bc_presc_list order wins
        — a deterministic tie-break for what would otherwise be a
        conflicting double-prescription."""
        vals: Dict[int, float] = {}
        for dof_idx, base_val, bc in _bc_presc_list:
            if _time_active(bc, t_now):
                amp = _eval_amp(bc.get('amp_expr', '1'), t_now)
                vals[dof_idx] = base_val * amp
        return vals

    def _p_set(t_now: float) -> frozenset:
        return frozenset(_active_bc_values(t_now).keys())

    def _build_u_bar_for(p_arr: np.ndarray, t_now: float) -> np.ndarray:
        vals = _active_bc_values(t_now)
        return np.array([vals.get(int(d), 0.0) for d in p_arr])

    def _dof_bc_value_if_active(dof_idx: int, t_probe: float) -> Optional[float]:
        """The single value a specific dof's own displacement BC(s) would
        prescribe at t_probe, or None if no BC is active on that dof at
        that instant. Used only to get a causal (backward-difference)
        estimate of a dof's true rate right up to the moment it's
        released — see the repartition block in the main loop below."""
        val = None
        for d, base_val, bc in _bc_presc_list:
            if d == dof_idx and _time_active(bc, t_probe):
                val = base_val * _eval_amp(bc.get('amp_expr', '1'), t_probe)
        return val

    all_dofs = set(range(ndof))

    # ── Newmark constants ──────────────────────────────────────────────────
    # dt is fixed for the whole solve — only WHICH dofs are prescribed
    # changes over time, not the timestep itself — so a0..a5 (and therefore
    # every Keff built below) are all still valid for any partition.
    a0 = 1. / (beta * dt ** 2)
    a1 = gamma / (beta * dt)
    a2 = 1. / (beta * dt)
    a3 = 1. / (2 * beta) - 1.
    a4 = gamma / beta - 1.
    a5 = (gamma / (2 * beta) - 1.) * dt

    _partition_cache: Dict[frozenset, dict] = {}

    def _get_partition(p_set: frozenset) -> dict:
        """Build (or fetch from cache) the free/prescribed K/M/C sub-blocks
        and factorized Keff for a given set of currently-prescribed dofs.
        Cached by p_set so a BC pattern that recurs later (e.g. periodic
        activation) doesn't pay for re-factorization twice."""
        cached = _partition_cache.get(p_set)
        if cached is not None:
            return cached
        p_arr = np.array(sorted(p_set), dtype=int)
        f_arr = np.array(sorted(all_dofs - p_set), dtype=int)
        if len(f_arr) == 0:
            part = dict(f=f_arr, p=p_arr, n_free=0)
            _partition_cache[p_set] = part
            return part
        Kf  = _sub(K_g, f_arr, f_arr)
        Kfp = _sub(K_g, f_arr, p_arr)
        Mfp = _sub(M_g, f_arr, p_arr)
        Kpf = _sub(K_g, p_arr, f_arr)
        Kpp = _sub(K_g, p_arr, p_arr)
        Mf  = _sub(M_g, f_arr, f_arr)
        Cf  = ray_alpha * Mf + ray_beta * Kf
        Cfp = ray_alpha * Mfp + ray_beta * Kfp
        Keff = Kf + a0 * Mf + a1 * Cf
        LU = _sparse_lu(Keff)          # SuperLU, factorised once per partition
        part = dict(f=f_arr, p=p_arr, n_free=len(f_arr), Kf=Kf, Kfp=Kfp, Mfp=Mfp,
                    Kpf=Kpf, Kpp=Kpp, Mf=Mf, Cf=Cf, Cfp=Cfp, LU=LU)
        _partition_cache[p_set] = part
        return part

    p_set_cur = _p_set(t_start)
    part = _get_partition(p_set_cur)
    if DEBUG:
        print(f"[DEBUG] p_set at t_start = {sorted(p_set_cur)}")
        print(f"[DEBUG] n_free at t_start = {part.get('n_free')}")
    if part['n_free'] == 0:
        res.message = "All DOFs are constrained at t_start — nothing to solve."
        return res


    # ── Initial conditions ────────────────────────────────────────────────
    ic_cfg = next((ic for ic in getattr(study, 'ics', [])
                   if ic.get('kind') == 'disp_vel'), None)
    u_full = np.zeros(ndof)
    v_full = np.zeros(ndof)

    # Pre-set prescribed DOFs to their values at t=t_start (including amp(t_start)).
    u_bar_0 = _build_u_bar_for(part['p'], t_start) if len(part['p']) > 0 else np.zeros(0)
    for ki, dof_idx in enumerate(part['p']):
        u_full[dof_idx] = u_bar_0[ki]

    if ic_cfg:
        ux0 = _eval_expr_si(ic_cfg.get('ux0_expr', '0'), ic_cfg.get('ux0_unit', 'm')) or 0.
        uy0 = _eval_expr_si(ic_cfg.get('uy0_expr', '0'), ic_cfg.get('uy0_unit', 'm')) or 0.
        vx0 = _eval_expr_si(ic_cfg.get('vx0_expr', '0'), ic_cfg.get('vx0_unit', 'm/s')) or 0.
        vy0 = _eval_expr_si(ic_cfg.get('vy0_expr', '0'), ic_cfg.get('vy0_unit', 'm/s')) or 0.
        for i in range(N):
            if dpn >= 2:
                if dpn * i + 0 not in p_set_cur:
                    u_full[dpn * i + 0] = ux0
                if dpn * i + 1 not in p_set_cur:
                    u_full[dpn * i + 1] = uy0
                v_full[dpn * i + 0] = vx0
                v_full[dpn * i + 1] = vy0

    # ── Timestep accuracy check ────────────────────────────────────────────
    # Newmark-β (β=0.25, γ=0.5) is unconditionally stable but produces
    # spurious high-frequency oscillations when dt >> T_min (the period of
    # the highest natural mode). The accuracy condition is roughly dt < T_min/π.
    # Estimate ω_max from the diagonal of K and M (Gershgorin upper bound):
    #   ω²_max ≈ max_i(K_ii / M_ii)
    # and warn if dt is too coarse for clean results. Uses the t_start
    # partition — a reasonable one-time estimate even though the partition
    # can later change.
    try:
        K_diag = part['Kf'].diagonal(); M_diag = part['Mf'].diagonal()
        valid = M_diag > 1e-30
        if valid.any():
            omega_max_sq = np.max(K_diag[valid] / M_diag[valid])
            if omega_max_sq > 0:
                omega_max = math.sqrt(omega_max_sq)
                T_min = 2 * math.pi / omega_max
                dt_rec = T_min / math.pi
                if dt > dt_rec * 10:
                    logger.warn(
                        f"[Newmark] dt={dt:.4g} s is very large relative to the "
                        f"estimated minimum period T_min≈{T_min:.4g} s "
                        f"(recommended dt < {dt_rec:.4g} s). "
                        f"High-frequency modes may produce spurious oscillations. "
                        f"Reduce dt or add Rayleigh damping.")
                elif dt > dt_rec:
                    logger.warn(
                        f"[Newmark] dt={dt:.4g} s exceeds the accuracy threshold "
                        f"dt_rec≈{dt_rec:.4g} s (T_min/π). "
                        f"Consider reducing dt or adding Rayleigh damping "
                        f"to suppress high-frequency ringing.")
    except Exception:
        pass  # non-critical — don't abort the solve

    # ── Effective load builder ─────────────────────────────────────────────
    # Full RHS for free DOFs at time t, for a GIVEN partition `part`:
    #   f_eff(t) = f_ext(t) - K_fp·ū(t) - C_fp·u̇_p(t) - M_fp·ü_p(t)
    #
    # For constant ū: u̇_p = ü_p = 0, only -K_fp·ū survives.
    # For time-varying ū: all three terms are active.
    # u̇_p and ü_p are estimated by central-difference at each call.
    def _build_F(t_now: float, part: dict, u_bar_prev=None, u_bar_cur=None, u_bar_next=None) -> np.ndarray:
        F = np.zeros(ndof)
        for load in study.loads:
            if not _time_active(load, t_now):
                continue
            amp = _eval_amp(load.get('amp_expr', '1'), t_now)
            kind = load.get('kind', '')
            ns_id = load.get('ns_id')
            nids = ns_node_sets.get(ns_id, set()) if ns_id else set()
            if kind == 'force':
                fx = (_eval_expr_si(load.get('fx_expr', '0'), load.get('fx_unit', 'N')) or 0.) * amp
                fy = (_eval_expr_si(load.get('fy_expr', '0'), load.get('fy_unit', 'N')) or 0.) * amp
                mz = (_eval_expr_si(load.get('mz_expr', '0'), load.get('mz_unit', 'N·m')) or 0.) * amp
                for nid in nids:
                    if nid not in nid2idx:
                        continue
                    i = nid2idx[nid]
                    F[dpn * i] += fx
                    F[dpn * i + 1] += fy
                    if dpn == 3:
                        F[dpn * i + 2] += mz
            elif kind == 'dist_load':
                # _apply_dist_load() is the stationary solver's edge-load
                # routine — it reads q1x_expr/q2x_expr etc. directly and has
                # no notion of time or amplitude at all. `amp` (computed
                # above from this load's amp_expr, and correctly applied to
                # the 'force' branch just above) must be applied HERE too,
                # or a distributed load silently loses its time-dependence
                # in every transient run: it gets assembled once at its full
                # nominal magnitude and then stays at that value for as
                # long as _time_active() says it's "on", regardless of
                # amp_expr. That turns an intended ramp (or any other
                # amp(t) profile) into an accidental step load — which,
                # correctly, is a completely different problem: on an
                # undamped or lightly-damped system a step load excites a
                # sustained free vibration around a fixed equilibrium
                # rather than the linear/ramp-tracking response a genuinely
                # slowly-applied load would produce (the exact symptom
                # reported: oscillation with no growth over time). Assemble
                # into a scratch vector and scale by amp before adding, so
                # _apply_dist_load's arc-length/element-family math is
                # unchanged and only the missing time-scaling is added.
                F_dist = np.zeros(ndof)
                _apply_dist_load(load, type('NS', (), {'tags': named_sel_store.get(ns_id).tags if named_sel_store else []})(),
                                 mesh, nid2idx, F_dist, dpn)
                F += amp * F_dist

        if thermal_load_elems and thermal_sampler is not None:
            T_field = thermal_sampler.sample('T', t_now)
            if T_field is not None:
                dT_full = np.asarray(T_field) - T_ref
                for dof_ids_e, idxs_e, W_e in thermal_load_elems:
                    dT_e = dT_full[idxs_e]
                    F_e = W_e @ dT_e
                    for k, gi in enumerate(dof_ids_e):
                        F[gi] += F_e[k]

        f_arr = part['f']; p_arr = part['p']
        F_free = F[f_arr]

        if len(p_arr) == 0:
            return F_free

        # Always subtract K_fp·ū(t)
        u_bar_t = u_bar_cur if u_bar_cur is not None else _build_u_bar_for(p_arr, t_now)
        F_free = F_free - part['Kfp'] @ u_bar_t

        # For time-varying BCs, also subtract C_fp·u̇_p and M_fp·ü_p
        if _any_time_varying and u_bar_prev is not None and u_bar_next is not None:
            u_dot_bar  = (u_bar_next - u_bar_prev) / (2.0 * dt)   # central diff
            u_ddot_bar = (u_bar_next - 2.0 * u_bar_t + u_bar_prev) / (dt ** 2)
            F_free = F_free - part['Cfp'] @ u_dot_bar - part['Mfp'] @ u_ddot_bar

        return F_free

    def _compute_initial_accel(t_now: float, part: dict) -> np.ndarray:
        """M·ü = f_eff(t_now) - K_ff·u_f - C_ff·v_f for the given partition,
        using the CURRENT full-state arrays u_full/v_full. Used both at the
        true start of the solve and every time the partition changes mid-run
        — the free-dof set has effectively just been "reborn", so its
        acceleration needs re-deriving from the instantaneous force balance
        rather than carried over from the old (differently-sized) state.

        Deliberately uses ONLY the quasi-static K_fp·ū(t_now) coupling term
        here — no C_fp·u̇_p / M_fp·ü_p. At any "rebirth" instant (t_start, or
        a BC just switching on/off) there is no valid PREVIOUS sample to
        difference against; the previous version tried anyway by reusing
        u_bar_prev0 = ū(t_now) as a stand-in for ū(t_now - dt), which is
        actually differencing across the very discontinuity the restart IS
        (e.g. a boundary's velocity stepping from 0 to some rate at t=0).
        For a ramp BC starting at t_start, that produced a spurious
        ü_p on the order of Δv/dt — many orders of magnitude too large —
        which fed straight into a_f via M_fp·ü_p, corrupting the very first
        Newmark step's RHS (its a3·a_f_cur term) and making the structure
        appear to jump into a deformed shape immediately, well before the
        BC itself had moved appreciably. Dropping the velocity/acceleration
        coupling term here and letting the per-step central difference in
        the main loop pick it up naturally from the SECOND step onward
        (where it sees three genuinely consecutive, smoothly-varying
        samples with no artificial kink) fixes that without needing any
        look-ahead or extra state."""
        f_arr = part['f']
        F0 = _build_F(t_now, part)
        u_f0 = u_full[f_arr]
        v_f0 = v_full[f_arr]
        rhs0 = F0 - part['Kf'] @ u_f0 - part['Cf'] @ v_f0
        try:
            return _sparse_lu(part['Mf'])(rhs0)
        except np.linalg.LinAlgError:
            return np.linalg.solve(part['Mf'].toarray(), rhs0)

    a_f = _compute_initial_accel(t_start, part)

    # ── Save the true initial state (t = t_start) ───────────────────────────
    # Without this, the earliest selectable postprocessing time was t_start+dt,
    # and the save schedule below (anchored at t_start+save_dt) would have no
    # t=0 reference point to align to.
    snap0 = _make_solid_snapshot(u_full, node_ids, res.node_coords,
                                 mesh, dpn, nid2idx, K_g, ns_node_sets,
                                 ns_entity_sets, named_sel_store,
                                 mat_ns_ids, ns_mat_params,
                                 material_params, elem_settings_store,
                                 is_1d, is_q if not is_1d else False,
                                 eorder, is_beam,
                                 thermal_sampler=thermal_sampler, T_ref=T_ref, t_snap=t_start)
    res.save_times.append(t_start); res.snapshots.append(snap0)

    # ── Time march ────────────────────────────────────────────────────────
    t = t_start
    u_f_cur = u_full[part['f']].copy()
    v_f_cur = v_full[part['f']].copy()
    a_f_cur = a_f.copy()

    # Cache u_bar at current step to avoid redundant evaluations
    u_bar_cur = _build_u_bar_for(part['p'], t) if len(part['p']) > 0 else np.zeros(0)

    n_repartitions = 0

    for step in range(n_steps):
        t_new = t_start + (step + 1) * dt

        # ── Check whether the set of active displacement BCs has changed ──
        # since the last step. If so, this dof set is no longer valid for
        # the matrices/factorization in `part`: some dofs may need to
        # rejoin the free system (their constraint lapsed) and/or some
        # free dofs may need to become prescribed (a new BC just started).
        # Freeze the current state into the full-ndof arrays, rebuild/fetch
        # the partition for the new set, and re-derive a fresh initial
        # acceleration for the (possibly different) free-dof set before
        # taking this step — exactly like restarting the integrator at
        # this instant, but with position/velocity carried over rather
        # than reset to rest.
        #
        # IMPORTANT: this must be checked at t_new, not t. The BC values
        # actually consumed by THIS step (u_bar_new, u_bar_next inside
        # _build_F/_build_u_bar_for below) are sampled at t_new — one dt
        # ahead of the pre-step time `t`. _time_active() uses an inclusive
        # t_start <= t <= t_end window, so on a BC's very last active step
        # (t == t_end), checking membership at `t` says "still active" while
        # the in-step value lookup at t_new (= t_end + dt) says "inactive"
        # and silently defaults that dof to 0.0. That mismatch used to
        # collapse the enforced displacement from its ramp value straight
        # to zero over a single step — one step before this repartition
        # block even noticed the BC had switched off — and it also broke
        # the release-velocity backward-difference just below (bc_val_t,
        # probed at the already-past-t_end time, came back None). Checking
        # _p_set at t_new keeps the partition-membership check in sync with
        # the same instant the BC's numeric value is evaluated at, so the
        # repartition (and the correct release velocity) happens on time.
        new_p_set = _p_set(t_new)
        if new_p_set != p_set_cur:
            u_full[part['f']] = u_f_cur
            if len(part['p']) > 0:
                for ki, dof_idx in enumerate(part['p']):
                    u_full[dof_idx] = u_bar_cur[ki]
                    # A dof that WAS prescribed keeps the velocity its own
                    # constraint was actually driving it at, right up until
                    # release — NOT zero. A moving boundary that's suddenly
                    # released keeps its momentum; forcing v=0 here would
                    # inject a fake, impulsive "braking" event that never
                    # existed in the physical model (this was flagged as a
                    # physically-wrong simplification — the fix is a plain
                    # backward difference of the constraint's own value,
                    # which needs no state beyond what's already being
                    # evaluated each step: only t and t-dt, both in the
                    # past, so it's fully causal).
                    bc_val_t    = _dof_bc_value_if_active(dof_idx, t)
                    bc_val_tm1  = _dof_bc_value_if_active(dof_idx, t - dt)
                    if bc_val_t is not None and bc_val_tm1 is not None:
                        v_full[dof_idx] = (bc_val_t - bc_val_tm1) / dt
                    # else: dof wasn't actually driven by a BC at t (or
                    # t-dt) despite being in the old prescribed set — leave
                    # whatever v_full already held (0 by default).
            v_full[part['f']] = v_f_cur

            p_set_cur = new_p_set
            part = _get_partition(p_set_cur)
            n_repartitions += 1
            if part['n_free'] == 0:
                res.message = (f"All DOFs became constrained at t={t:.4g} s — "
                               f"solve stopped early after {n_repartitions} "
                               f"BC repartition(s).")
                res.success = True
                return res

            u_f_cur = u_full[part['f']].copy()
            v_f_cur = v_full[part['f']].copy()
            a_f_cur = _compute_initial_accel(t, part)
            u_bar_cur = _build_u_bar_for(part['p'], t) if len(part['p']) > 0 else np.zeros(0)

        f = part['f']; p = part['p']
        Mf = part['Mf']; Cf = part['Cf']; LU = part['LU']
        solve = LU                      # callable returned by _sparse_lu

        if len(p) > 0:
            about_to_change = (_p_set(t_new + dt) != p_set_cur)
            if about_to_change:
                u_bar_new = _build_u_bar_for(p, t_new)
                F_new = _build_F(t_new, part, u_bar_cur=u_bar_new)   # quasi-static only, no cliff
                u_bar_cur = u_bar_new
            else:
                u_bar_prev = u_bar_cur
                u_bar_next = _build_u_bar_for(p, t_new + dt)
                u_bar_new  = _build_u_bar_for(p, t_new)
                F_new = _build_F(t_new, part, u_bar_prev=u_bar_prev, u_bar_cur=u_bar_new, u_bar_next=u_bar_next)
                u_bar_cur = u_bar_new
        else:
            F_new = _build_F(t_new, part)

        rhs = (F_new
               + Mf @ (a0 * u_f_cur + a2 * v_f_cur + a3 * a_f_cur)
               + Cf @ (a1 * u_f_cur + a4 * v_f_cur + a5 * a_f_cur))
        u_new = solve(rhs)
        a_new = a0 * (u_new - u_f_cur) - a2 * v_f_cur - a3 * a_f_cur
        v_new = v_f_cur + dt * ((1 - gamma) * a_f_cur + gamma * a_new)

        u_f_cur = u_new
        v_f_cur = v_new
        a_f_cur = a_new
        t = t_new

        # Save snapshot at requested intervals
        if t >= next_save - dt * 1e-6:
            u_snap = np.zeros(ndof)
            u_snap[f] = u_f_cur
            # Overwrite prescribed DOFs with their exact values at this time —
            # prevents drift when amp(t) changes and ensures postproc shows
            # the correct enforced displacement, not the integrator's approximation.
            if len(p) > 0:
                for ki, dof_idx in enumerate(p):
                    u_snap[dof_idx] = u_bar_cur[ki]
            snap = _make_solid_snapshot(u_snap, node_ids, res.node_coords,
                                        mesh, dpn, nid2idx, K_g, ns_node_sets,
                                        ns_entity_sets, named_sel_store,
                                        mat_ns_ids, ns_mat_params,
                                        material_params, elem_settings_store,
                                        is_1d, is_q if not is_1d else False,
                                        eorder, is_beam,
                                        thermal_sampler=thermal_sampler, T_ref=T_ref, t_snap=t)
            res.save_times.append(t)
            res.snapshots.append(snap)
            next_save += save_dt
            if progress_callback:
                pct = 100 * (step + 1) / n_steps
                progress_callback(pct, t)

    # Ensure final snapshot is saved
    if not res.snapshots or res.save_times[-1] < t_end - 1e-6:
        u_snap = np.zeros(ndof)
        u_snap[part['f']] = u_f_cur
        if len(part['p']) > 0:
            u_bar_final = _build_u_bar_for(part['p'], t)
            for ki, dof_idx in enumerate(part['p']):
                u_snap[dof_idx] = u_bar_final[ki]
        snap = _make_solid_snapshot(u_snap, node_ids, res.node_coords,
                                    mesh, dpn, nid2idx, K_g, ns_node_sets,
                                    ns_entity_sets, named_sel_store,
                                    mat_ns_ids, ns_mat_params,
                                    material_params, elem_settings_store,
                                    is_1d, is_q if not is_1d else False,
                                    eorder, is_beam,
                                    thermal_sampler=thermal_sampler, T_ref=T_ref, t_snap=t)
        res.save_times.append(t)
        res.snapshots.append(snap)

    if DEBUG:
        if res.snapshots:
            last = res.snapshots[-1]
            print(f"[DEBUG] Final snapshot: ux min/max = {last.ux.min():.6e}/{last.ux.max():.6e}")
            if hasattr(last, 'ur') and last.ur is not None:
                print(f"[DEBUG] Final snapshot: ur min/max = {last.ur.min():.6e}/{last.ur.max():.6e}")
            else:
                print("[DEBUG] Final snapshot: ur is None or not present")
        else:
            print("[DEBUG] No snapshots saved!")

    res.success = True

    # ── Reaction force summary (at final step, using the last-active partition) ──
    if len(part['p']) > 0 and res.snapshots:
        u_f_fin = u_f_cur
        u_bar_fin = _build_u_bar_for(part['p'], t)
        F_ext_p = np.zeros(len(part['p']))
        react_p = part['Kpf'] @ u_f_fin + part['Kpp'] @ u_bar_fin - F_ext_p
        known_mask_tr = np.zeros(ndof, dtype=bool)
        for d in part['p']:
            known_mask_tr[d] = True
        F_full_tr = np.zeros(ndof)
        for ki, d in enumerate(part['p']):
            F_full_tr[d] = react_p[ki]
        react_forces, react_totals = _extract_reactions(
            F_full_tr, known_mask_tr, nid2idx, node_ids, study, named_sel_store,
            dofs_per_node=dpn)
        if res.snapshots:
            res.snapshots[-1].reaction_forces = react_forces
            res.snapshots[-1].reaction_totals = react_totals
        react_lines = _reaction_summary_lines(react_totals, named_sel_store)
        react_str = ("\n" + "\n".join(react_lines)) if react_lines else ""
    else:
        react_str = ""

    phase_tag = "time-varying" if _any_time_varying else "constant"
    repart_tag = f" · {n_repartitions} BC repartition(s)" if n_repartitions else ""
    res.message = (f"Transient solid solved ✓  |  {N} nodes · {n_steps} steps"
                   f" · {len(res.snapshots)} snapshots  [{phase_tag} BCs]{repart_tag}"
                   f"{react_str}")
    return res

def _make_solid_snapshot(u_full, node_ids, node_coords, mesh, dpn, nid2idx,
                          K_g, ns_node_sets, ns_entity_sets, named_sel_store,
                          mat_ns_ids, ns_mat_params, material_params,
                          elem_settings_store, is_1d, is_q, eorder, is_beam,
                          thermal_sampler=None, T_ref=293.15, t_snap=0.0):
    """Build a SolverResult from a displacement snapshot for post-processing.

    thermal_sampler / T_ref / t_snap: when a thermal_strain coupling load is
    active, stress/strain recovery must subtract the thermal eigenstrain
    (elastic strain = total strain − ε_thermal) — otherwise, in the common
    case of a heavily-constrained model where u ≈ 0, the recovered stress
    would collapse to ≈0 instead of the correct thermally-induced stress.
    """
    r = SolverResult(); r.success=True
    r.node_ids    = node_ids
    r.node_coords = node_coords
    N = len(node_ids)
    # .copy() is required here, not optional: u_full[0::2] etc. are strided
    # NumPy views, not copies. The very first snapshot (t = t_start) is
    # built by handing this function the SAME u_full array the time-march
    # loop keeps mutating in place afterward (at every BC repartition event,
    # e.g. u_full[dof_idx] = u_bar_cur[ki]). Without .copy(), r.ux/r.uy/r.ur
    # would just be live windows onto that buffer, so the "t=0" snapshot
    # would silently change to reflect whatever u_full happens to contain
    # by the time the solve finishes and results get serialized — showing
    # a later (and, combined with the repartition-timing bug above, a
    # corrupted) state under the t=0 label instead of the true initial one.
    # Per-step snapshots elsewhere already pass a freshly-allocated u_snap,
    # so they were never affected — only this first call was at risk.
    if dpn == 2:
        r.ux = u_full[0::2].copy(); r.uy = u_full[1::2].copy()
        # No rotational DOF exists for 2-DOF/node elements (truss / 2-D
        # continuum). Leave r.ur as None (its SolverResult default) rather
        # than a zero array — postproc uses "ur is not None" to decide
        # whether an element has rotation DOFs at all (truss vs. beam).
        # A zero-filled array here previously made trusses look like
        # zero-rotation beams and rendered them with Hermite-cubic
        # (curved) interpolation instead of a straight line.
        r.ur = None
    elif dpn == 3:
        r.ux = u_full[0::3].copy(); r.uy = u_full[1::3].copy(); r.ur = u_full[2::3].copy()
    r.u_mag = np.sqrt(r.ux**2 + r.uy**2)

    # Stress recovery — evaluated at each element's LOCAL NODE positions
    # (matching the stationary solver's post.py-consistent approach), not
    # just the element centroid. This is what lets averaged (node_*) and
    # non-averaged (elem_nodal_*) contour display agree with the stationary
    # solver, and is also what principal stresses / Tresca need: evaluating
    # only at the centroid would produce one value per element and no usable
    # nodal field.
    r.node_vmises  = np.zeros(N); r.node_sxx = np.zeros(N)
    r.node_syy     = np.zeros(N); r.node_sxy = np.zeros(N)
    r.node_exx     = np.zeros(N); r.node_eyy = np.zeros(N); r.node_exy = np.zeros(N)
    r.node_s1      = np.zeros(N); r.node_s2  = np.zeros(N); r.node_s3 = np.zeros(N)
    r.node_tresca  = np.zeros(N)
    ne = len(mesh.elements)
    r.elem_vmises  = np.zeros(ne)
    r.elem_sxx     = np.zeros(ne)
    r.elem_syy     = np.zeros(ne)
    r.elem_sxy     = np.zeros(ne)
    r.elem_exx     = np.zeros(ne)
    r.elem_eyy     = np.zeros(ne)
    r.elem_exy     = np.zeros(ne)
    r.elem_s1      = np.zeros(ne); r.elem_s2 = np.zeros(ne); r.elem_s3 = np.zeros(ne)
    r.elem_tresca  = np.zeros(ne)
    _zero = np.zeros(1)
    r.elem_nodal_vmises = [_zero]*ne
    r.elem_nodal_sxx    = [_zero]*ne
    r.elem_nodal_syy    = [_zero]*ne
    r.elem_nodal_sxy    = [_zero]*ne
    r.elem_nodal_exx    = [_zero]*ne
    r.elem_nodal_eyy    = [_zero]*ne
    r.elem_nodal_exy    = [_zero]*ne
    r.elem_nodal_s1     = [_zero]*ne
    r.elem_nodal_s2     = [_zero]*ne
    r.elem_nodal_s3     = [_zero]*ne
    r.elem_nodal_tresca = [_zero]*ne
    r.elem_gauss_map    = {}

    # 1D elements: tag the family. Beam stress/strain are UNDEFINED (NaN),
    # same convention as the stationary beam solve — see
    # BEAM_UNDEFINED_NODE_ATTRS. (Truss transient stress recovery isn't
    # implemented in this snapshot builder; those arrays are left as-is.)
    if is_1d:
        r.element_family = 'beam' if is_beam else 'truss'
        if is_beam:
            for a in BEAM_UNDEFINED_NODE_ATTRS: setattr(r, a, np.full(N, np.nan))
            for a in BEAM_UNDEFINED_ELEM_ATTRS: setattr(r, a, np.full(ne, np.nan))
            _nan1 = np.full(1, np.nan)
            for a in ("elem_nodal_vmises", "elem_nodal_sxx", "elem_nodal_syy",
                      "elem_nodal_sxy", "elem_nodal_exx", "elem_nodal_eyy",
                      "elem_nodal_exy", "elem_nodal_s1", "elem_nodal_s2",
                      "elem_nodal_s3", "elem_nodal_tresca"):
                setattr(r, a, [_nan1] * ne)

    # For 2D elements: recover stress properly
    if not is_1d:
        nodes = mesh.nodes
        if   is_q and eorder==2: ec=QuadQuadratic()
        elif is_q:                ec=QuadLinear()
        elif eorder==2:           ec=TriQuadratic()
        else:                     ec=TriLinear()

        _local_nodes = {
            (False, 1): np.array([(0,0),(1,0),(0,1)], dtype=float),
            (False, 2): np.array([(0,0),(1,0),(0,1),(0.5,0),(0.5,0.5),(0,0.5)], dtype=float),
            (True,  1): np.array([(-1,-1),(1,-1),(1,1),(-1,1)], dtype=float),
            (True,  2): np.array([(-1,-1),(1,-1),(1,1),(-1,1),
                                   (0,-1),(1,0),(0,1),(-1,0)], dtype=float),
        }[(is_q, eorder)]

        node_stress_sum = np.zeros((N,3)); node_strain_sum = np.zeros((N,3))
        node_princ_sum  = np.zeros((N,3)); node_trc_sum    = np.zeros(N)
        node_vm_sum     = np.zeros(N)
        node_stress_cnt = np.zeros(N)
        ns_ids_2d = [ns.id for ns in named_sel_store.all() if ns.dim==2] if named_sel_store else []
        all_ns_ids = sorted(set(mat_ns_ids))

        for ei, elem in enumerate(mesh.elements):
            nids=[int(x) for x in elem.node_ids]
            if any(nid not in nid2idx for nid in nids): continue
            idxs=[nid2idx[nid] for nid in nids]
            coords_e=np.array([nodes[nid].coords[:2] for nid in nids])
            u_e=np.array([u_full[dpn*i+d] for i in idxs for d in range(dpn)])
            etag=getattr(elem,'entity_tag',None)
            ns_ids=(_elem_matching_ns_ids_by_entity(etag,ns_entity_sets,ns_ids_2d)
                    if etag else _elem_matching_ns_ids(nids,ns_node_sets,all_ns_ids))
            ns_id=ns_ids[0] if ns_ids else None
            mp=ns_mat_params.get(ns_id,material_params) if ns_id else material_params
            E=mp.get('E',210e9); nu=mp.get('nu',0.3)
            esf=(elem_settings_store.get_by_ns(ns_id).fields
                 if elem_settings_store and ns_id and elem_settings_store.get_by_ns(ns_id) else {})
            ps=esf.get('planar_state','Plane Stress')
            D=_D(E,nu,ps)
            alpha_e = mp.get('alpha')
            T_field = None
            if thermal_sampler is not None and alpha_e is not None:
                T_field = thermal_sampler.sample('T', t_snap)

            n_local = len(nids)
            raw_sxx=[]; raw_syy=[]; raw_sxy=[]; raw_vm=[]
            raw_exx=[]; raw_eyy=[]; raw_exy=[]
            raw_s1=[];  raw_s2=[];  raw_s3=[];  raw_trc=[]
            for li in range(n_local):
                xi, eta = _local_nodes[li] if li < len(_local_nodes) else _local_nodes[-1]
                try:
                    B,_=ec.B_matrix(coords_e, float(xi), float(eta))
                    eps_e=B@u_e                      # [exx, eyy, gamma_xy] -- total (mechanical) strain
                    eps_th_e = np.zeros(3)
                    dT_c = 0.0
                    if T_field is not None:
                        N_sf = ec.shape_functions(float(xi), float(eta))
                        T_c = float(N_sf @ np.asarray(T_field)[idxs])
                        dT_c = T_c - T_ref
                        # plane strain: (1+nu)*alpha, see _alpha_inplane
                        eps_th_e = _alpha_inplane(alpha_e, nu, ps)*dT_c*np.array([1.,1.,0.])
                    s_e=D@(eps_e-eps_th_e)           # stress from ELASTIC strain only
                    sx, sy, sxy_c = float(s_e[0]), float(s_e[1]), float(s_e[2])
                    sz = _sigma_z(E, nu, alpha_e if T_field is not None else None, dT_c, sx, sy, ps)
                    vm = math.sqrt(max(0., 0.5*(
                        (sx-sy)**2 + (sy-sz)**2 + (sz-sx)**2 + 6*sxy_c**2)))
                    T3 = np.array([[sx, sxy_c, 0.], [sxy_c, sy, 0.], [0., 0., sz]])
                    eigv = np.linalg.eigvalsh(T3)
                    s1_c, s2_c, s3_c = float(eigv[2]), float(eigv[1]), float(eigv[0])
                    trc_c = max(abs(s1_c-s2_c), abs(s2_c-s3_c), abs(s3_c-s1_c))
                    raw_sxx.append(sx); raw_syy.append(sy); raw_sxy.append(sxy_c)
                    raw_vm.append(vm)
                    raw_exx.append(float(eps_e[0])); raw_eyy.append(float(eps_e[1])); raw_exy.append(float(eps_e[2]))
                    raw_s1.append(s1_c); raw_s2.append(s2_c); raw_s3.append(s3_c)
                    raw_trc.append(trc_c)
                except Exception:
                    raw_sxx.append(0.); raw_syy.append(0.); raw_sxy.append(0.); raw_vm.append(0.)
                    raw_exx.append(0.); raw_eyy.append(0.); raw_exy.append(0.)
                    raw_s1.append(0.);  raw_s2.append(0.);  raw_s3.append(0.); raw_trc.append(0.)

            nodal_sxx=np.array(raw_sxx); nodal_syy=np.array(raw_syy); nodal_sxy=np.array(raw_sxy)
            nodal_vm =np.array(raw_vm)
            nodal_exx=np.array(raw_exx); nodal_eyy=np.array(raw_eyy); nodal_exy=np.array(raw_exy)
            nodal_s1 =np.array(raw_s1);  nodal_s2 =np.array(raw_s2);  nodal_s3=np.array(raw_s3)
            nodal_trc=np.array(raw_trc)

            r.elem_nodal_sxx[ei]=nodal_sxx;  r.elem_nodal_syy[ei]=nodal_syy
            r.elem_nodal_sxy[ei]=nodal_sxy;  r.elem_nodal_vmises[ei]=nodal_vm
            r.elem_nodal_exx[ei]=nodal_exx;  r.elem_nodal_eyy[ei]=nodal_eyy; r.elem_nodal_exy[ei]=nodal_exy
            r.elem_nodal_s1[ei]=nodal_s1; r.elem_nodal_s2[ei]=nodal_s2; r.elem_nodal_s3[ei]=nodal_s3
            r.elem_nodal_tresca[ei]=nodal_trc

            r.elem_sxx[ei]=float(nodal_sxx.mean()); r.elem_syy[ei]=float(nodal_syy.mean())
            r.elem_sxy[ei]=float(nodal_sxy.mean()); r.elem_vmises[ei]=float(nodal_vm.mean())
            r.elem_exx[ei]=float(nodal_exx.mean()); r.elem_eyy[ei]=float(nodal_eyy.mean()); r.elem_exy[ei]=float(nodal_exy.mean())
            r.elem_s1[ei]=float(nodal_s1.mean()); r.elem_s2[ei]=float(nodal_s2.mean()); r.elem_s3[ei]=float(nodal_s3.mean())
            r.elem_tresca[ei]=float(nodal_trc.mean())

            for li, nid_i in enumerate(idxs):
                node_stress_sum[nid_i]+=[nodal_sxx[li],nodal_syy[li],nodal_sxy[li]]
                node_strain_sum[nid_i]+=[nodal_exx[li],nodal_eyy[li],nodal_exy[li]]
                node_princ_sum[nid_i] +=[nodal_s1[li],nodal_s2[li],nodal_s3[li]]
                node_trc_sum[nid_i]   += nodal_trc[li]
                node_vm_sum[nid_i]    += nodal_vm[li]
                node_stress_cnt[nid_i]+=1

        for i in range(N):
            if node_stress_cnt[i]>0:
                s=node_stress_sum[i]/node_stress_cnt[i]
                e=node_strain_sum[i]/node_stress_cnt[i]
                p=node_princ_sum[i]/node_stress_cnt[i]
                r.node_sxx[i]=s[0]; r.node_syy[i]=s[1]; r.node_sxy[i]=s[2]
                r.node_exx[i]=e[0]; r.node_eyy[i]=e[1]; r.node_exy[i]=e[2]
                r.node_s1[i]=p[0]; r.node_s2[i]=p[1]; r.node_s3[i]=p[2]
                r.node_tresca[i]=node_trc_sum[i]/node_stress_cnt[i]
                # Average of the per-element nodal von Mises values (each formed
                # from the full 3-D tensor incl. sigma_z), exactly as for Tresca and
                # as in the stationary solver. Recomputing it from the averaged
                # in-plane stresses would imply sigma_z = 0 (wrong in plane strain).
                r.node_vmises[i]=node_vm_sum[i]/node_stress_cnt[i]

    return r


# ══════════════════════════════════════════════════════════════════════════════
#  run_thermal_transient
# ══════════════════════════════════════════════════════════════════════════════

def run_thermal_transient(mesh, study, material_params: dict,
                           named_sel_store=None,
                           mat_assign_store=None,
                           mat_store=None,
                           elem_settings_store=None,
                           progress_callback=None,
                           study_store=None,
                           coupled_parents: Optional[dict] = None) -> TransientResult:
    """
    Assemble and time-integrate the heat equation with generalised-θ method
    (θ=0.5 → Crank-Nicolson, θ=1.0 → Backward Euler).

    Supports: ThermalTruss1D (bar), T3, T6, Q4, Q8.
    Initial temperature from study.ics (kind='init_temp').
    Prescribed temperatures, heat flux, convection and heat sources read from
    study.bcs / study.loads with amp_expr(t) support.
    """
    res = TransientResult(); res.kind = 'transient_thermal'

    # ── Time settings ─────────────────────────────────────────────────────
    ts_cfg = next((ic for ic in getattr(study,'ics',[])
                   if ic.get('kind')=='time_settings'), None)
    if ts_cfg is None:
        res.message = ("No time settings found.\n"
                       "Go to Physics → Study → Time Settings and click Apply.")
        return res

    def _ts(k, uk, default):
        v=_eval_expr_si(ts_cfg.get(k,''), ts_cfg.get(uk,'s'))
        return v if v is not None else default

    t_start    = _ts('t_start',   't_start_unit', 0.0)
    t_end      = _ts('t_end',     't_end_unit',   100.)
    dt         = _ts('dt',        'dt_unit',       1.0)
    save_every = _ts('save_every','save_unit',     10.)
    theta_raw  = _eval_expr_si(str(ts_cfg.get('theta', 0.5)), '')
    theta      = theta_raw if theta_raw is not None else 0.5

    if dt<=0 or t_end<=t_start:
        res.message = f"Invalid time settings: t∈[{t_start},{t_end}], dt={dt}"; return res

    n_steps  = int(round((t_end-t_start)/dt))
    save_dt  = max(dt, save_every)
    next_save= t_start + save_dt

    # ── Mesh setup ────────────────────────────────────────────────────────
    if mesh is None or not getattr(mesh,'elements',None):
        res.message="No mesh."; return res

    sample  = mesh.elements[0]
    nn_s    = len(sample.node_ids)
    etype_s = str(getattr(sample,'etype','')).lower()
    is_1d   = (nn_s in (2,3) and 'tri' not in etype_s and 'quad' not in etype_s)

    nodes    = mesh.nodes
    node_ids = sorted(nodes.keys())
    nid2idx  = {nid:i for i,nid in enumerate(node_ids)}
    N        = len(node_ids)
    res.node_ids    = node_ids
    res.node_coords = np.array([[nodes[nid].coords[0],nodes[nid].coords[1]]
                                  for nid in node_ids])

    # ── NS / material lookup ──────────────────────────────────────────────
    ns_node_sets   = _build_ns_node_sets(mesh,named_sel_store) if named_sel_store else {}
    ns_entity_sets = _build_ns_entity_sets(named_sel_store)    if named_sel_store else {}

    mat_ns_ids:List[int]=[]; ns_mat_params:Dict[int,dict]={}
    if mat_assign_store and mat_store:
        for assign in mat_assign_store.all():
            mat=mat_store.by_id(assign.mat_id)
            if mat is None: continue
            k_cond=mat.get_si("k"); rho_m=mat.get_si("rho"); cp=mat.get_si("cp")
            if None in (k_cond,rho_m,cp):
                res.message=f"Material missing k, ρ or cp for NS#{assign.ns_id}"; return res
            mp = {'k':k_cond,'rho':rho_m,'cp':cp}
            E_m = mat.get_si("E"); nu_m = mat.get_si("nu"); alpha_m = mat.get_si("alpha")
            if E_m is not None:     mp['E'] = E_m
            if nu_m is not None:    mp['nu'] = nu_m
            if alpha_m is not None: mp['alpha'] = alpha_m
            ns_mat_params[assign.ns_id] = mp
            mat_ns_ids.append(assign.ns_id)

    def _get_mat_th(ns_id):
        return ns_mat_params.get(ns_id, material_params)

    # ── Cross-study coupling: thermoelastic load (from a Solid Mechanics parent) ──
    # Linear thermoelastic source term Q = -T0*alpha*(E/(1-2nu))*d(exx+eyy)/dt for plane strain,
    # Q = -T0*alpha*(E/(1-nu))*d(exx+eyy)/dt for plane stress.
    # Implemented as a per-element, evenly-split-to-nodes source (matching this
    # solver's existing 'heat_source' load convention) rather than a full
    # Gauss-integrated FEM load, to stay consistent with how heat sources are
    # already handled elsewhere in this file.
    thermoelastic_load, thermoelastic_sampler = _resolve_coupling_load(
        study, 'thermoelastic', 'Solid Mechanics', study_store, coupled_parents)
    thermoelastic_T0 = 293.15
    thermoelastic_elems: List[tuple] = []   # (node_ids_e, coeff_e) — coeff includes volume
    if thermoelastic_load is not None and not is_1d:
        thermoelastic_T0 = _eval_expr_si(thermoelastic_load.get('T0_expr', '293.15'),
                                         thermoelastic_load.get('T0_unit', 'K')) or 293.15
        ns_ids_2d_te = [ns.id for ns in named_sel_store.all() if ns.dim==2] if named_sel_store else []
        for elem in mesh.elements:
            nids=[int(x) for x in elem.node_ids]
            if any(nid not in nid2idx for nid in nids): continue
            etag=getattr(elem,'entity_tag',None)
            ns_ids=(_elem_matching_ns_ids_by_entity(etag,ns_entity_sets,ns_ids_2d_te)
                    if etag else _elem_matching_ns_ids(nids,ns_node_sets,sorted(set(mat_ns_ids))))
            ns_id=ns_ids[0] if ns_ids else None
            mp=_get_mat_th(ns_id)
            E_e=mp.get('E'); nu_e=mp.get('nu'); alpha_e=mp.get('alpha')
            esf=(elem_settings_store.get_by_ns(ns_id).fields
                 if elem_settings_store and ns_id and elem_settings_store.get_by_ns(ns_id) else {})
            ps_te = esf.get('planar_state', 'Plane Stress')
            # Plane strain (eps_z = 0): tr(eps) = exx+eyy and the 3-D factor E/(1-2nu) applies.
            # Plane stress (sigma_z = 0): the in-plane sensitivity is E/(1-nu) instead.
            _den_te = (1-nu_e) if ps_te == 'Plane Stress' else (1-2*nu_e) if nu_e is not None else 0.0
            if E_e is None or nu_e is None or alpha_e is None or abs(_den_te)<1e-9:
                continue    # this element's material has no structural/CTE data — no contribution
            t_si=_eval_expr_si(esf.get('thickness_expr','0.01'),esf.get('thickness_unit','m')) or 0.01
            corners=np.array([nodes[nid].coords[:2] for nid in nids[:4 if len(nids)>=4 else 3]])
            # Shoelace formula on corner nodes (exact for straight-sided elements).
            xs, ys = corners[:,0], corners[:,1]
            area = 0.5*abs(np.dot(xs, np.roll(ys,-1)) - np.dot(ys, np.roll(xs,-1)))
            volume = area * t_si
            coeff = -thermoelastic_T0 * alpha_e * (E_e/_den_te) * volume
            thermoelastic_elems.append((nids, coeff))

    # ── Assemble global K (conductivity) and C (capacity) ─────────────────
    # Sparse assembly: (row, col, value) triplets -> CSR (see _to_csr) after the
    # convection diagonal has been added below.
    _kr,_kc,_kv=[],[],[]; _cr,_cc,_cv=[],[],[]
    elem_k: Dict[int,float] = {}; elem_t: Dict[int,float] = {}
    elem_gauss: Dict[int,str] = {}

    if is_1d:
        th_elem = ThermalTruss1D()
        for ei, elem in enumerate(mesh.elements):
            nids=[int(x) for x in elem.node_ids]
            if any(nid not in nid2idx for nid in nids): continue
            idxs=[nid2idx[nid] for nid in nids]
            coords_e=np.array([nodes[nid].coords[:2] for nid in nids])
            ns_ids=_elem_matching_ns_ids(nids,ns_node_sets,sorted(set(mat_ns_ids)))
            ns_id=ns_ids[0] if ns_ids else None
            mp=_get_mat_th(ns_id)
            k=mp.get('k',50.); rho=mp.get('rho',7850.); cp=mp.get('cp',500.)

            esf=(elem_settings_store.get_by_ns(ns_id).fields
                 if elem_settings_store and ns_id and elem_settings_store.get_by_ns(ns_id) else {})
            A_si=_eval_expr_si(esf.get('A_expr','0.0001'),esf.get('A_unit','m²')) or 1e-4
            elem_k[ei]=k; elem_t[ei]=A_si; elem_gauss[ei]='Enhanced'

            Ke=th_elem.Ke(coords_e,k,A_si)
            Ce=_ce_truss_1d(coords_e,rho,cp,A_si)
            _scatter(_kr,_kc,_kv,idxs,Ke); _scatter(_cr,_cc,_cv,idxs,Ce)
    else:
        is_q   = any(k in etype_s for k in ('quad','quadrilateral'))
        eorder = 2 if ((is_q and nn_s>=8) or (not is_q and nn_s>=6)) else 1
        if   is_q and eorder==2: th_cls=ThermalQuadQuadratic()
        elif is_q:                th_cls=ThermalQuadLinear()
        elif eorder==2:           th_cls=ThermalTriQuadratic()
        else:                     th_cls=ThermalTriLinear()

        ns_ids_2d=[ns.id for ns in named_sel_store.all() if ns.dim==2] if named_sel_store else []
        for ei, elem in enumerate(mesh.elements):
            nids=[int(x) for x in elem.node_ids]
            if any(nid not in nid2idx for nid in nids): continue
            idxs=[nid2idx[nid] for nid in nids]
            coords_e=np.array([nodes[nid].coords[:2] for nid in nids])
            etag=getattr(elem,'entity_tag',None)
            ns_ids=(_elem_matching_ns_ids_by_entity(etag,ns_entity_sets,ns_ids_2d)
                    if etag else _elem_matching_ns_ids(nids,ns_node_sets,sorted(set(mat_ns_ids))))
            ns_id=ns_ids[0] if ns_ids else None
            mp=_get_mat_th(ns_id)
            k=mp.get('k',50.); rho=mp.get('rho',7850.); cp=mp.get('cp',500.)
            esf=(elem_settings_store.get_by_ns(ns_id).fields
                 if elem_settings_store and ns_id and elem_settings_store.get_by_ns(ns_id) else {})
            t_si=_eval_expr_si(esf.get('thickness_expr','0.01'),esf.get('thickness_unit','m')) or 0.01
            gauss=esf.get('integration','Enhanced')
            elem_k[ei]=k; elem_t[ei]=t_si; elem_gauss[ei]=gauss

            Ke=th_cls.Ke(coords_e,k,t_si,gauss)
            if   is_q and eorder==2: Ce=_ce_q8_hrz(coords_e,rho,cp,t_si)
            elif is_q:               Ce=_ce_q4(coords_e,rho,cp,t_si)
            elif eorder==2:          Ce=_ce_tri6_hrz(coords_e,rho,cp,t_si)
            else:                    Ce=_ce_tri3(coords_e,rho,cp,t_si)

            _scatter(_kr,_kc,_kv,idxs,Ke); _scatter(_cr,_cc,_cv,idxs,Ce)

    # ── Initial temperature ───────────────────────────────────────────────
    # First check ICs (kind='init_temp' in study.ics), then BCs (kind='init_temp')
    T0_val = 293.15   # default
    for ic in getattr(study,'ics',[]):
        if ic.get('kind')=='init_temp':
            v=_eval_expr_si(ic.get('T0_expr','293.15'),ic.get('T0_unit','K'))
            if v is not None: T0_val=v; break
    for bc in study.bcs:
        if bc.get('kind')=='init_temp':
            v=_eval_expr_si(bc.get('T_expr','293.15'),bc.get('T_unit','K'))
            if v is not None: T0_val=v; break

    T_full = np.full(N, T0_val)

    # ── Prescribed temperature BCs — TIME-DEPENDENT free/constrained split ──
    # A node can be targeted by MORE THAN ONE temp_bc entry, each with its
    # own [t_start,t_end] window, so a user can build up a piecewise
    # temperature history on one boundary (e.g. T=300K for t∈[0,1], then a
    # different T(t) for t∈[1,3]).
    #
    # Just like the structural solver, a Dirichlet (prescribed-temperature)
    # BC doesn't only change a value — it changes WHICH nodes are even part
    # of the free (solved) thermal system. A node with no currently-active
    # temp_bc must actually rejoin the free system (conducting normally with
    # its neighbors again), not just have its held value silently ignored.
    # So instead of one fixed free/constrained split for the whole solve,
    # the split is now a function of time, and Keff_th_full's free/
    # constrained slice (and the Rannacher-startup matrix) are rebuilt —
    # or fetched from a cache — whenever the active set changes.
    constrained_nodes: Dict[int,list] = {}   # nid → [bc dict, ...]
    for bc in study.bcs:
        if bc.get('kind')!='temp_bc': continue
        ns_id=bc.get('ns_id'); nids=ns_node_sets.get(ns_id,set()) if ns_id else set()
        for nid in nids:
            if nid in nid2idx: constrained_nodes.setdefault(nid, []).append(bc)

    def _c_set_th(t_now: float) -> frozenset:
        """Set of node-array indices with >=1 ACTIVE temp_bc at t_now."""
        s = set()
        for nid, bc_list in constrained_nodes.items():
            for bc in bc_list:
                if _time_active(bc, t_now):
                    s.add(nid2idx[nid]); break
        return frozenset(s)

    def _apply_dirichlet(T_cur:np.ndarray, t_now:float)->np.ndarray:
        T_new=T_cur.copy()
        for nid,bc_list in constrained_nodes.items():
            # Among however many temp_bc entries target this node, use
            # whichever is active right now (last-active-in-list wins if
            # two genuinely overlap — a defined, deterministic tie-break for
            # what would otherwise be a conflicting double-prescription).
            # If none are active, leave T_new untouched here — the node is
            # handled as a genuinely free DOF by the repartitioned solve
            # below, not held at its old value.
            active_bc = None
            for bc in bc_list:
                if _time_active(bc, t_now):
                    active_bc = bc
            if active_bc is None:
                continue
            T_base=_eval_expr_si(active_bc.get('T_expr','300'),active_bc.get('T_unit','K')) or 300.
            amp=_eval_amp(active_bc.get('amp_expr','1'),t_now)
            T_new[nid2idx[nid]]=T_base*amp
        return T_new

    def _build_F_th(t_now:float)->np.ndarray:
        """Build thermal load vector, full length N (all DOFs)."""
        F=np.zeros(N)
        for bc in study.bcs:
            if bc.get('kind') not in ('heat_flux','convection'): continue
            if not _time_active(bc,t_now): continue
            amp=_eval_amp(bc.get('amp_expr','1'),t_now)
            ns_id=bc.get('ns_id'); nids=ns_node_sets.get(ns_id,set()) if ns_id else set()
            kind=bc.get('kind')
            if kind=='heat_flux':
                q=(_eval_expr_si(bc.get('q_expr','0'),bc.get('q_unit','W/m²')) or 0.)*amp
                t_thk=float(bc.get('thickness',1.0))
                # Distribute equally to all nodes in the group (consistent: use edge integration)
                for nid in nids:
                    if nid in nid2idx: F[nid2idx[nid]]+=q*t_thk/max(len(nids),1)
            elif kind=='convection':
                h=(_eval_expr_si(bc.get('h_expr','25'),bc.get('h_unit','W/(m²·K)')) or 0.)*amp
                Tinf=_eval_expr_si(bc.get('Tinf_expr','293.15'),bc.get('Tinf_unit','K')) or 293.15
                t_thk=float(bc.get('thickness',1.0))
                for nid in nids:
                    if nid in nid2idx: F[nid2idx[nid]]+=h*Tinf*t_thk/max(len(nids),1)
        for ld in study.loads:
            if ld.get('kind') not in ('heat_flux','heat_source'): continue
            if not _time_active(ld,t_now): continue
            amp=_eval_amp(ld.get('amp_expr','1'),t_now)
            ns_id=ld.get('ns_id'); nids=ns_node_sets.get(ns_id,set()) if ns_id else set()
            kind=ld.get('kind')
            if kind=='heat_flux':
                q=(_eval_expr_si(ld.get('q_expr','0'),ld.get('q_unit','W/m²')) or 0.)*amp
                t_thk=float(ld.get('thickness',1.0))
                for nid in nids:
                    if nid in nid2idx: F[nid2idx[nid]]+=q*t_thk/max(len(nids),1)
            elif kind=='heat_source':
                Q=(_eval_expr_si(ld.get('Q_expr','0'),ld.get('Q_unit','W/m³')) or 0.)*amp
                for nid in nids:
                    if nid in nid2idx: F[nid2idx[nid]]+=Q/max(len(nids),1)

        if thermoelastic_elems and thermoelastic_sampler is not None:
            exx0 = thermoelastic_sampler.sample('node_exx', t_now-dt)
            eyy0 = thermoelastic_sampler.sample('node_eyy', t_now-dt)
            exx1 = thermoelastic_sampler.sample('node_exx', t_now)
            eyy1 = thermoelastic_sampler.sample('node_eyy', t_now)
            if exx0 is not None and eyy0 is not None and exx1 is not None and eyy1 is not None:
                trace0 = np.asarray(exx0) + np.asarray(eyy0)
                trace1 = np.asarray(exx1) + np.asarray(eyy1)
                dtrace_dt_full = (trace1 - trace0) / dt
                for nids_e, coeff_e in thermoelastic_elems:
                    idxs_e = [nid2idx[nid] for nid in nids_e]
                    rate_e = float(np.mean(dtrace_dt_full[idxs_e]))
                    Q_e = coeff_e * rate_e            # total power [W] for this element
                    for nid in nids_e:
                        F[nid2idx[nid]] += Q_e/len(nids_e)

        return F

    # Convection stiffness contribution (Robin BC) — added directly to the
    # GLOBAL conductivity matrix, so it correctly appears in the free-free
    # block AND remains available if a convection node ever also couples to
    # a constrained node's row.
    for bc in study.bcs:
        if bc.get('kind')!='convection': continue
        ns_id=bc.get('ns_id'); nids_set=ns_node_sets.get(ns_id,set()) if ns_id else set()
        h=_eval_expr_si(bc.get('h_expr','25'),bc.get('h_unit','W/(m²·K)')) or 25.
        t_thk=float(bc.get('thickness',1.0))
        for nid in nids_set:
            if nid in nid2idx:
                i=nid2idx[nid]
                _kr.append(np.array([i])); _kc.append(np.array([i]))
                _kv.append(np.array([h*t_thk/max(len(nids_set),1)]))

    # ── Effective (theta-weighted) system matrices, kept at FULL size ──────
    # CRITICAL: prescribed-temperature (Dirichlet) DOFs are NOT simply
    # dropped from the system. Free interior nodes are still thermally
    # coupled to them through K_fc (conduction) and C_fc (capacity) — that
    # coupling is exactly how heat conducts in from a fixed-temperature
    # boundary. It is moved to the right-hand side as a *known* term (since
    # the boundary temperature at each time is known), not discarded:
    #
    #   Keff_ff @ Tf_new = rhs_f_full - Keff_fc @ Tc_new
    #
    # These full-size matrices don't depend on the free/constrained split —
    # only their SLICING (and factorization) does, so they're built once and
    # sliced fresh by _get_th_partition() whenever the active BC set changes.
    K_g = _to_csr(_kr,_kc,_kv,N); C_g = _to_csr(_cr,_cc,_cv,N)
    del _kr,_kc,_kv,_cr,_cc,_cv
    Keff_th_full    = (C_g/dt + theta*K_g).tocsr()
    Keff_start_full = (C_g/dt + 1.0*K_g).tocsr()   # Backward-Euler, for Rannacher startup
    # Explicit-side operators C/dt - (1-theta_step) K, one per distinct theta_step
    # (built once; the original code rebuilt a dense N x N matrix every step).
    _rhs_op_cache: Dict[float, csr_matrix] = {}
    def _rhs_op(th: float):
        op = _rhs_op_cache.get(th)
        if op is None:
            op = (C_g/dt - (1-th)*K_g).tocsr()
            _rhs_op_cache[th] = op
        return op

    _th_partition_cache: Dict[frozenset, dict] = {}

    def _get_th_partition(c_set: frozenset) -> dict:
        cached = _th_partition_cache.get(c_set)
        if cached is not None:
            return cached
        c_arr = np.array(sorted(c_set), dtype=int)
        f_arr = np.array(sorted(set(range(N)) - c_set), dtype=int)
        if len(f_arr) == 0:
            part = dict(f=f_arr, c=c_arr, n_free=0)
            _th_partition_cache[c_set] = part
            return part
        LU_th  = _sparse_lu(_sub(Keff_th_full, f_arr, f_arr))
        Kfc_th = _sub(Keff_th_full, f_arr, c_arr) if len(c_arr) else None
        LU_start  = _sparse_lu(_sub(Keff_start_full, f_arr, f_arr))
        Kfc_start = _sub(Keff_start_full, f_arr, c_arr) if len(c_arr) else None
        part = dict(f=f_arr, c=c_arr, n_free=len(f_arr),
                    LU_th=LU_th, Kfc_th=Kfc_th, LU_start=LU_start, Kfc_start=Kfc_start)
        _th_partition_cache[c_set] = part
        return part

    c_set_cur = _c_set_th(t_start)
    part = _get_th_partition(c_set_cur)
    if part['n_free'] == 0:
        res.message = "All temperature DOFs are prescribed — nothing to solve."
        return res

    # ── Rannacher-smoothing startup ─────────────────────────────────────────
    # A generalised-theta scheme with theta < 1 (e.g. Crank-Nicolson, theta=0.5)
    # is unconditionally *stable* but not monotonicity-preserving: a sudden
    # boundary/flux jump imposed at t_start (a step function in time — exactly
    # what a freshly-applied BC/load is) triggers a decaying numerical
    # oscillation ("ringing") for the first few steps whenever dt is not tiny
    # compared to the local mesh diffusion time. That ringing shows up as an
    # unphysical overshoot/undershoot concentrated at the boundary — easy to
    # mistake for "the BC isn't propagating" when it's really noise riding on
    # top of the true (correct) diffusion front.
    #
    # The standard fix is to take the first couple of steps with theta=1
    # (Backward Euler — stable AND monotone) to damp the irregular startup
    # transient, then switch to the requested theta for the remaining,
    # smoother part of the solve. This changes nothing about steady-state or
    # long-time accuracy; it only cleans up the first ~2 steps of the WHOLE
    # simulation (not re-applied at a later repartition boundary).
    n_startup = min(2, n_steps) if theta < 0.999 else 0

    T_cur = _apply_dirichlet(T_full, t_start)

    # ── Save the true initial state (t = t_start) ───────────────────────────
    snap0 = _make_thermal_snapshot(T_cur, node_ids, res.node_coords,
                                   mesh, nodes, nid2idx, N, is_1d,
                                   elem_k, elem_t, elem_gauss)
    res.save_times.append(t_start); res.snapshots.append(snap0)

    n_repartitions = 0
    t = t_start

    for step in range(n_steps):
        t_new    = t_start + (step+1)*dt
        th_step  = 1.0 if step < n_startup else theta

        new_c_set = _c_set_th(t)
        if new_c_set != c_set_cur:
            # T_cur is already a full-N array holding the current value for
            # every node (free or constrained), so no separate state merge
            # is needed — just rebuild/fetch the partition for the new set
            # and keep marching. A node that just lost its BC keeps whatever
            # value it last held as its own free-DOF starting point (a
            # physically sensible continuity), and a node that just gained
            # a BC gets snapped onto its prescribed value below.
            c_set_cur = new_c_set
            part = _get_th_partition(c_set_cur)
            n_repartitions += 1
            if part['n_free'] == 0:
                res.message = (f"All temperature DOFs became prescribed at "
                               f"t={t:.4g} s — solve stopped early after "
                               f"{n_repartitions} BC repartition(s).")
                res.success = True
                return res

        f = part['f']; c = part['c']

        T_cur = _apply_dirichlet(T_cur, t_new)      # T_cur[c] now holds Tc_new
        F_old = _build_F_th(t_start + step*dt)
        F_new = _build_F_th(t_new)
        rhs_full = _rhs_op(th_step)@T_cur + (1-th_step)*F_old + th_step*F_new

        if step < n_startup:
            Kfc = part['Kfc_start']; LU = part['LU_start']
        else:
            Kfc = part['Kfc_th']; LU = part['LU_th']
        rhs_f = rhs_full[f] - (Kfc @ T_cur[c] if Kfc is not None else 0.0)

        T_f_new = LU(rhs_f)
        T_cur[f] = T_f_new
        T_cur    = _apply_dirichlet(T_cur, t_new)
        t = t_new

        if t_new >= next_save - dt*1e-6:
            snap = _make_thermal_snapshot(T_cur, node_ids, res.node_coords,
                                          mesh, nodes, nid2idx, N, is_1d,
                                          elem_k, elem_t, elem_gauss)
            res.save_times.append(t_new); res.snapshots.append(snap)
            next_save += save_dt
            if progress_callback:
                progress_callback(100*(step+1)/n_steps, t_new)

    if not res.snapshots or res.save_times[-1] < t_end - dt*1e-6:
        snap = _make_thermal_snapshot(T_cur, node_ids, res.node_coords,
                                      mesh, nodes, nid2idx, N, is_1d,
                                      elem_k, elem_t, elem_gauss)
        res.save_times.append(t_start+n_steps*dt); res.snapshots.append(snap)

    res.success = True
    repart_tag = f" · {n_repartitions} BC repartition(s)" if n_repartitions else ""
    res.message = (f"Transient thermal solved ✓  |  {N} nodes · {n_steps} steps"
                   f" · {len(res.snapshots)} snapshots saved{repart_tag}")
    return res


def _make_thermal_snapshot(T_full, node_ids, node_coords, mesh, nodes, nid2idx,
                           N, is_1d_mesh, elem_k, elem_t, elem_gauss):
    """Build a ThermalResult from a temperature snapshot, including the
    gradient (∇T) and heat flux (q = -k·∇T) fields — computed with the same
    shared helper the stationary thermal solver uses, from the per-element
    material data captured during system assembly."""
    r = ThermalResult(); r.success=True
    r.node_ids    = node_ids
    r.node_coords = node_coords
    r.T           = T_full.copy()
    gf = _compute_thermal_gradflux(T_full, mesh, nodes, node_ids, nid2idx, N,
                                   is_1d_mesh, elem_k, elem_t, elem_gauss)
    for key, val in gf.items():
        setattr(r, key, val)
    r.kind = 'thermal'
    return r
