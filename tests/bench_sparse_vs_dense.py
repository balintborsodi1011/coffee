#!/usr/bin/env python3
"""
bench_sparse_vs_dense.py -- stand-alone benchmark of the COFFEE sparse solution path
=====================================================================================

Reproduces the two performance tables of thesis Section "Measured performance"
(sparse SuperLU path vs. the dense LU path that COFFEE replaced).

Requirements: Python >= 3.9, numpy, scipy.  (psutil is optional.)  No GUI, gmsh or
PySide6 is needed and the COFFEE package need not be installed.

Everything that is timed is a *verbatim copy* of code in feaapp/solver.py (the copies
are marked "verbatim from feaapp/solver.py, lines a-b" below):

  * Q4 conductivity matrix          ThermalQuadLinear.Ke
  * Q4 heat-capacity matrix         _ce_q4
  * Q4 plane-stress stiffness       QuadLinear.Ke  and  _D
  * Q4 consistent mass matrix       _me_q4
  * triplet scatter / CSR assembly  _scatter, _to_csr
  * sub-block slicing               _sub
  * SuperLU wrapper                 _sparse_lu   (scipy.sparse.linalg.splu)
  * stationary partition + solve    _sparse_solve (incl. the dense condition-number check)

The time-stepping loops re-implement run_thermal_transient (generalised-theta with the
Rannacher start-up, two cached factorizations, pre-built sparse right-hand-side operator)
and run_solid_transient (Newmark-beta with Rayleigh damping, K_eff = K + a0*M + a1*C
factorized once, initial acceleration from a factorization of M_ff) for a constant
prescribed set.  The "dense (previous)" implementation is the same algorithm with dense
NumPy/LAPACK matrices (np.ix_ scatter, scipy.linalg.lu_factor / lu_solve, and -- for heat --
the dense matrix C/dt - (1-theta)K formed anew at every step).

Usage
-----
    python bench_sparse_vs_dense.py                 # full run (tens of minutes)
    python bench_sparse_vs_dense.py --quick         # small sizes, a few minutes
    python bench_sparse_vs_dense.py --part factorization
    python bench_sparse_vs_dense.py --part transient --dense-limit 7000
    python bench_sparse_vs_dense.py --verify-coffee path/to/coffee_scriptable
                                                    # check the embedded copies against
                                                    # the real feaapp/solver.py and exit

Results are printed, and written to --outdir (default ./bench_results):
    environment.json, factorization.csv, transient.csv, tables.tex, report.txt
Send those files (or just report.txt) back to have the thesis section rewritten.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, csc_matrix, coo_matrix
from scipy.sparse.linalg import spsolve, splu
import scipy.linalg as sla

# ======================================================================================
#  Element and sparse helper code -- VERBATIM COPIES from feaapp/solver.py
# ======================================================================================

# --- verbatim from feaapp/solver.py, lines 106-135 ---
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


# --- verbatim from feaapp/solver.py, lines 2405-2448 ---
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


# --- verbatim from feaapp/solver.py, lines 3280-3282 ---
def _q4_N(xi, eta):
    return 0.25*np.array([(1-xi)*(1-eta),(1+xi)*(1-eta),
                           (1+xi)*(1+eta),(1-xi)*(1+eta)])


# --- verbatim from feaapp/solver.py, lines 3345-3359 ---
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


# --- verbatim from feaapp/solver.py, lines 3522-3533 ---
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


# --- verbatim from feaapp/solver.py, lines 492-495 ---
def _D(E, nu, planar_state):
    if planar_state=='Plane Stress':
        return (E/(1-nu**2))*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    return (E/((1+nu)*(1-2*nu)))*np.array([[1-nu,nu,0],[nu,1-nu,0],[0,0,(1-2*nu)/2]])


# --- verbatim from feaapp/solver.py, lines 646-659 ---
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


# --- verbatim from feaapp/solver.py, lines 662-670 ---
def _scatter(rows, cols, vals, dof_ids, Ae):
    """Append element matrix `Ae` (global indices `dof_ids`) to the triplet lists of a
    global sparse matrix.  Entries that several elements contribute to the same
    (row, col) are summed when the triplets are converted by _to_csr()."""
    d = np.asarray(dof_ids, dtype=np.int64)
    n = len(d)
    rows.append(np.repeat(d, n))
    cols.append(np.tile(d, n))
    vals.append(np.asarray(Ae, dtype=float).ravel())


# --- verbatim from feaapp/solver.py, lines 673-679 ---
def _to_csr(rows, cols, vals, n):
    """Triplet lists -> n x n CSR matrix (duplicates summed)."""
    if not rows:
        return csr_matrix((n, n))
    return coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()


# --- verbatim from feaapp/solver.py, lines 682-687 ---
def _sub(A, r, c):
    """Sub-block A[r, c] of a CSR matrix for index arrays r and c (an empty block
    stays sparse, with the right shape)."""
    if len(r) == 0 or len(c) == 0:
        return csr_matrix((len(r), len(c)))
    return A[r][:, c]


# --- verbatim from feaapp/solver.py, lines 588-636 ---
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


# ======================================================================================
#  Environment helpers
# ======================================================================================

def peak_rss_mb() -> float:
    """Peak resident set size of this process in MB (Linux/macOS: ru_maxrss,
    Windows: PeakWorkingSetSize)."""
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0
    except ImportError:
        pass
    try:
        import psutil
        mi = psutil.Process().memory_info()
        v = getattr(mi, "peak_wset", 0) or mi.rss
        if v: return v / (1024.0 ** 2)
    except Exception:
        pass
    try:  # Windows without psutil
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        gpmi = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        gpmi.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        gpmi.restype = wintypes.BOOL
        if not gpmi(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float("nan")
        return pmc.PeakWorkingSetSize / (1024.0 ** 2)
    except Exception:
        return float("nan")


def cpu_name() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "win32":
            out = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True,
                                 text=True).stdout.split("\n")
            names = [x.strip() for x in out[1:] if x.strip()]
            if names:
                return names[0]
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def total_ram_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().total / 1024 ** 3
    except Exception:
        pass
    try:
        if sys.platform.startswith("linux"):
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) / 1024 ** 2
    except Exception:
        pass
    return float("nan")


def environment() -> dict:
    return dict(cpu=cpu_name(), logical_cpus=os.cpu_count(), ram_gb=round(total_ram_gb(), 1),
                os=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, scipy=__import__("scipy").__version__,
                blas=_blas_info())


def _blas_info() -> str:
    try:
        cfg = np.show_config(mode="dicts")
        return str(cfg.get("Build Dependencies", {}).get("blas", {}).get("name", "?"))
    except Exception:
        return "?"


def best_of(fn, repeats: int, slow_s: float = 5.0):
    """Best wall time of fn() over `repeats` runs; a run slower than `slow_s` is not
    repeated.  Returns (best_seconds, last_result)."""
    best, res = float("inf"), None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
        if dt > slow_s:
            break
    return best, res


# ======================================================================================
#  Structured Q4 meshes and global assembly (element loop identical to the solvers)
# ======================================================================================

def q4_grid(nx: int, ny: int, h: float = 0.01):
    """Nodes of an nx-by-ny element rectangle (node id = j*(nx+1)+i, counter-clockwise
    element connectivity as used by COFFEE's Q4)."""
    xs = np.arange(nx + 1) * h
    ys = np.arange(ny + 1) * h
    X, Y = np.meshgrid(xs, ys)
    coords = np.column_stack([X.ravel(), Y.ravel()])
    conn = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            conn.append([n0, n0 + 1, n0 + nx + 2, n0 + nx + 1])
    return coords, np.array(conn, dtype=int)


def assemble_sparse(coords, conn, dofs_per_node, elem_fn):
    """Triplet assembly exactly as in run_*_transient (_scatter + _to_csr).
    elem_fn(nodes) -> tuple of element matrices; returns tuple of CSR matrices."""
    N = len(coords) * dofs_per_node
    acc = None
    for en in conn:
        mats = elem_fn(coords[en])
        if acc is None:
            acc = [([], [], []) for _ in mats]
        dof = (en[:, None] * dofs_per_node + np.arange(dofs_per_node)[None, :]).ravel()
        for (r, c, v), Ae in zip(acc, mats):
            _scatter(r, c, v, dof, Ae)
    return tuple(_to_csr(r, c, v, N) for (r, c, v) in acc)


def assemble_dense(coords, conn, dofs_per_node, elem_fn):
    """Dense assembly of the previous implementation: np.ix_ scatter-add into N x N."""
    N = len(coords) * dofs_per_node
    out = None
    for en in conn:
        mats = elem_fn(coords[en])
        if out is None:
            out = [np.zeros((N, N)) for _ in mats]
        dof = (en[:, None] * dofs_per_node + np.arange(dofs_per_node)[None, :]).ravel()
        for A, Ae in zip(out, mats):
            A[np.ix_(dof, dof)] += Ae
    return tuple(out)


# Material data of the benchmarks (values do not influence the cost, only realism)
HEAT = dict(k=50.0, rho=7850.0, cp=500.0, t=1.0, T0=300.0, Tbar=500.0, theta=0.5, dt=1.0)
SOLID = dict(E=210e9, nu=0.3, rho=7800.0, t=0.01, beta=0.25, gamma=0.5,
             alpha_R=0.0, beta_R=1e-5, dt=1e-4, Fy=-1000.0, state="Plane Stress")


def heat_elem(nodes):
    th = ThermalQuadLinear()
    return (th.Ke(nodes, HEAT["k"], HEAT["t"], "Enhanced"),
            _ce_q4(nodes, HEAT["rho"], HEAT["cp"], HEAT["t"]))


def solid_elem(nodes):
    D = _D(SOLID["E"], SOLID["nu"], SOLID["state"])
    return (QuadLinear().Ke(nodes, D, SOLID["t"], "Enhanced"),
            _me_q4(nodes, SOLID["rho"], SOLID["t"]))


# ======================================================================================
#  PART A -- factorization benchmark  (thesis Table "bench")
# ======================================================================================

def part_factorization(sizes, repeats, cond_limit, solve_reps=20):
    """n x n NODES (n-1 x n-1 Q4 elements), left node column prescribed,
    N_f = n(n-1) unknowns.  Effective matrix C/dt + theta*K as in the thermal solver."""
    rows = []
    for n in sizes:
        coords, conn = q4_grid(n - 1, n - 1, h=1.0 / (n - 1))
        t0 = time.perf_counter()
        K, C = assemble_sparse(coords, conn, 1, heat_elem)
        t_asm = time.perf_counter() - t0
        N = n * n
        c = np.arange(0, N, n)                        # left column (i = 0)
        f = np.setdiff1d(np.arange(N), c)
        Nf = len(f)
        dt, th = HEAT["dt"], HEAT["theta"]
        Keff = (C / dt + th * K).tocsr()

        # index slicing of the full matrix (needed for every new prescribed set)
        Kd = Keff.toarray()
        t_slice_d, Aff_d = best_of(lambda: Kd[np.ix_(f, f)], repeats)
        t_slice_s, Aff_s = best_of(lambda: _sub(Keff, f, f), repeats)
        Aff_c = csc_matrix(Aff_s)

        t_fd, lu_d = best_of(lambda: sla.lu_factor(Aff_d), repeats)
        t_fs, lu_s = best_of(lambda: splu(Aff_c), repeats)

        rng = np.random.default_rng(0)
        b = rng.standard_normal(Nf)

        def many(fn):
            def run():
                for _ in range(solve_reps):
                    x = fn()
                return x
            return run
        t_sd, xd = best_of(many(lambda: sla.lu_solve(lu_d, b)), repeats)
        t_ss, xs = best_of(many(lambda: lu_s.solve(b)), repeats)
        t_sd /= solve_reps
        t_ss /= solve_reps
        rel = float(np.linalg.norm(xd - xs) / np.linalg.norm(xd))

        nnz_lu = lu_s.L.nnz + lu_s.U.nnz
        mem_dense = Nf * Nf * 8 / 1e6                   # MB, N_f^2 doubles
        mem_lu = nnz_lu * 12 / 1e6                      # MB, 8 B value + 4 B index

        # condition-number check of the stationary matrix K_AA (as in _sparse_solve)
        t_cond = float("nan")
        if Nf <= cond_limit:
            KAA = _sub(K.tocsr(), f, f)
            t_cond, _ = best_of(lambda: np.linalg.cond(KAA.toarray()), 1)

        row = dict(n=n, N=N, Nf=Nf, nnz_K=K.nnz, assembly_s=t_asm,
                   slice_dense_s=t_slice_d, slice_sparse_s=t_slice_s,
                   fact_dense_s=t_fd, fact_sparse_s=t_fs,
                   solve_dense_ms=t_sd * 1e3, solve_sparse_ms=t_ss * 1e3,
                   mem_dense_MB=mem_dense, mem_LU_MB=mem_lu, nnz_LU=nnz_lu,
                   fill_per_dof=nnz_lu / Nf, cond_check_s=t_cond, rel_diff=rel)
        rows.append(row)
        print(f"  n={n:4d}  Nf={Nf:6d}  fact dense/sparse = {t_fd:9.4f} / {t_fs:8.4f} s"
              f"   solve = {t_sd*1e3:8.3f} / {t_ss*1e3:7.3f} ms   rel.diff = {rel:.1e}",
              flush=True)
        del Kd, Aff_d, lu_d
    return rows


def stationary_solve_demo(n):
    """One stationary solve through the *unchanged* _sparse_solve(), for the sentence
    'the conditioning check dominates the stationary solve'. Returns (total_s, lu_only_s)."""
    coords, conn = q4_grid(n - 1, n - 1, h=1.0 / (n - 1))
    K, _ = assemble_sparse(coords, conn, 1, heat_elem)
    N = n * n
    U_obj = np.array([None] * N, dtype=object)
    for i in range(0, N, n):
        U_obj[i] = 500.0
    P = np.zeros(N)
    t0 = time.perf_counter()
    res = _sparse_solve(K.tocsc(), U_obj, P)
    t_total = time.perf_counter() - t0
    known = np.array([u is not None for u in U_obj])
    KAA = K.tocsr()[~known][:, ~known].tocsc()
    t0 = time.perf_counter()
    lu = splu(KAA)
    lu.solve(np.ones(KAA.shape[0]))
    t_lu = time.perf_counter() - t0
    return t_total, t_lu, res[4]


# ======================================================================================
#  PART B -- complete transient runs  (thesis Table "bench-transient")
# ======================================================================================

def run_heat(nx, ny, impl, steps):
    """Transient Q4 heat conduction, generalised theta (Crank-Nicolson, theta=0.5) with
    Rannacher start-up (2 backward-Euler steps), left edge prescribed to Tbar."""
    p = HEAT
    dt, th = p["dt"], p["theta"]
    coords, conn = q4_grid(nx, ny)
    N = len(coords)
    c = np.arange(0, N, nx + 1)
    f = np.setdiff1d(np.arange(N), c)
    n_startup = min(2, steps) if th < 0.999 else 0
    T = np.full(N, p["T0"])
    T[c] = p["Tbar"]
    F_old = F_new = np.zeros(N)

    t0 = time.perf_counter()
    if impl == "sparse":
        K, C = assemble_sparse(coords, conn, 1, heat_elem)
        Keff_th = (C / dt + th * K).tocsr()
        Keff_st = (C / dt + 1.0 * K).tocsr()
        ops = {}

        def rhs_op(thv):
            if thv not in ops:
                ops[thv] = (C / dt - (1 - thv) * K).tocsr()
            return ops[thv]
        LU_th = _sparse_lu(_sub(Keff_th, f, f)); Kfc_th = _sub(Keff_th, f, c)
        LU_st = _sparse_lu(_sub(Keff_st, f, f)); Kfc_st = _sub(Keff_st, f, c)
        for s in range(steps):
            ths = 1.0 if s < n_startup else th
            T[c] = p["Tbar"]
            rhs = rhs_op(ths) @ T + (1 - ths) * F_old + ths * F_new
            LU, Kfc = (LU_st, Kfc_st) if s < n_startup else (LU_th, Kfc_th)
            T[f] = LU(rhs[f] - Kfc @ T[c])
    else:
        K, C = assemble_dense(coords, conn, 1, heat_elem)
        Keff_th = C / dt + th * K
        Keff_st = C / dt + 1.0 * K
        lu_th = sla.lu_factor(Keff_th[np.ix_(f, f)]); Kfc_th = Keff_th[np.ix_(f, c)]
        lu_st = sla.lu_factor(Keff_st[np.ix_(f, f)]); Kfc_st = Keff_st[np.ix_(f, c)]
        for s in range(steps):
            ths = 1.0 if s < n_startup else th
            T[c] = p["Tbar"]
            op = C / dt - (1 - ths) * K          # new dense N x N matrix every step
            rhs = op @ T + (1 - ths) * F_old + ths * F_new
            lu, Kfc = (lu_st, Kfc_st) if s < n_startup else (lu_th, Kfc_th)
            T[f] = sla.lu_solve(lu, rhs[f] - Kfc @ T[c])
    wall = time.perf_counter() - t0
    return wall, T, N, N - len(c)


def run_solid(nx, ny, impl, steps):
    """Transient Q4 plane-stress dynamics: Newmark (beta=1/4, gamma=1/2) with Rayleigh
    damping; left edge clamped, constant vertical point force on every right-edge node."""
    p = SOLID
    dt, beta, gam = p["dt"], p["beta"], p["gamma"]
    aR, bR = p["alpha_R"], p["beta_R"]
    a0 = 1 / (beta * dt ** 2); a1 = gam / (beta * dt); a2 = 1 / (beta * dt)
    a3 = 1 / (2 * beta) - 1; a4 = gam / beta - 1; a5 = dt * (gam / (2 * beta) - 1)
    coords, conn = q4_grid(nx, ny)
    nn = len(coords); ndof = 2 * nn
    left = np.arange(0, nn, nx + 1)
    pdofs = np.sort(np.concatenate([2 * left, 2 * left + 1]))
    fdofs = np.setdiff1d(np.arange(ndof), pdofs)
    right = np.arange(nx, nn, nx + 1)
    F = np.zeros(ndof)
    F[2 * right + 1] = p["Fy"]
    Ff = F[fdofs]

    t0 = time.perf_counter()
    if impl == "sparse":
        K, M = assemble_sparse(coords, conn, 2, solid_elem)
        Kf = _sub(K, fdofs, fdofs); Mf = _sub(M, fdofs, fdofs)
        Cf = aR * Mf + bR * Kf
        LU = _sparse_lu(Kf + a0 * Mf + a1 * Cf)
        u = np.zeros(len(fdofs)); v = np.zeros(len(fdofs))
        a = _sparse_lu(Mf)(Ff - Kf @ u - Cf @ v)
        for _ in range(steps):
            rhs = Ff + Mf @ (a0 * u + a2 * v + a3 * a) + Cf @ (a1 * u + a4 * v + a5 * a)
            un = LU(rhs)
            an = a0 * (un - u) - a2 * v - a3 * a
            v = v + dt * ((1 - gam) * a + gam * an)
            u, a = un, an
    else:
        K, M = assemble_dense(coords, conn, 2, solid_elem)
        Kf = K[np.ix_(fdofs, fdofs)]; Mf = M[np.ix_(fdofs, fdofs)]
        del K, M
        Cf = aR * Mf + bR * Kf
        lu = sla.lu_factor(Kf + a0 * Mf + a1 * Cf)
        u = np.zeros(len(fdofs)); v = np.zeros(len(fdofs))
        a = sla.solve(Mf, Ff - Kf @ u - Cf @ v)
        for _ in range(steps):
            rhs = Ff + Mf @ (a0 * u + a2 * v + a3 * a) + Cf @ (a1 * u + a4 * v + a5 * a)
            un = sla.lu_solve(lu, rhs)
            an = a0 * (un - u) - a2 * v - a3 * a
            v = v + dt * ((1 - gam) * a + gam * an)
            u, a = un, an
    wall = time.perf_counter() - t0
    full = np.zeros(ndof); full[fdofs] = u
    return wall, full, nn, ndof


def worker_main(spec_json):
    """Child process: run ONE case so that peak memory is that of this case alone."""
    s = json.loads(spec_json)
    fn = run_heat if s["physics"] == "heat" else run_solid
    wall, field, nn, ndof = fn(s["nx"], s["ny"], s["impl"], s["steps"])
    np.save(s["out"], field)
    print(json.dumps(dict(wall_s=wall, peak_MB=peak_rss_mb(), nodes=nn, dofs=ndof)))


def run_case(physics, nx, ny, impl, steps, tmpdir):
    out = os.path.join(tmpdir, f"{physics}_{nx}x{ny}_{impl}.npy")
    spec = json.dumps(dict(physics=physics, nx=nx, ny=ny, impl=impl, steps=steps, out=out))
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", spec],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr.strip().splitlines()[-1:] or ["failed"]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    res["field_file"] = out
    return res, None


def part_transient(heat_meshes, solid_meshes, steps, dense_limit, tmpdir):
    rows = []
    for physics, meshes in (("heat", heat_meshes), ("solid", solid_meshes)):
        for (nx, ny) in meshes:
            nn = (nx + 1) * (ny + 1)
            ndof = nn if physics == "heat" else 2 * nn
            res = {}
            for impl in ("dense", "sparse"):
                if impl == "dense" and ndof > dense_limit:
                    res[impl] = None
                    continue
                r, err = run_case(physics, nx, ny, impl, steps, tmpdir)
                res[impl] = r
                if r is None:
                    print(f"  {physics} {nx}x{ny} {impl}: FAILED {err}", flush=True)
            diff = float("nan")
            if res["dense"] and res["sparse"]:
                a = np.load(res["dense"]["field_file"]); b = np.load(res["sparse"]["field_file"])
                scale = np.linalg.norm(a) or 1.0
                diff = float(np.linalg.norm(a - b) / scale)
            for impl in ("dense", "sparse"):
                r = res[impl]
                rows.append(dict(physics=physics, nx=nx, ny=ny, nodes=nn, dofs=ndof,
                                 impl=impl, steps=steps,
                                 time_s=(r or {}).get("wall_s", float("nan")),
                                 peak_MB=(r or {}).get("peak_MB", float("nan")),
                                 rel_diff_dense_vs_sparse=diff if impl == "sparse" else float("nan")))
            d, s = res["dense"], res["sparse"]
            print(f"  {physics:5s} {nx:3d}x{ny:<3d} nodes={nn:6d} dofs={ndof:6d}  "
                  f"dense: {('%.2f s / %.0f MB' % (d['wall_s'], d['peak_MB'])) if d else 'skipped':>18s}   "
                  f"sparse: {('%.2f s / %.0f MB' % (s['wall_s'], s['peak_MB'])) if s else 'FAILED':>18s}   "
                  f"rel.diff={diff:.1e}", flush=True)
    return rows


# ======================================================================================
#  Verification of the embedded copies against the real solver.py
# ======================================================================================

def verify_coffee(path):
    import importlib
    import types
    path = os.path.abspath(path)
    if os.path.isdir(os.path.join(path, "coffee_scriptable")):
        path = os.path.join(path, "coffee_scriptable")
    # solver.py only needs `logger` (data_model) and `DEBUG` (app_globals) from the rest of
    # the package.  Load it through a light-weight stand-in package so that neither the GUI
    # (PySide6) nor gmsh has to be importable for this check.
    pkg = types.ModuleType("feaapp"); pkg.__path__ = [os.path.join(path, "feaapp")]
    dm = types.ModuleType("feaapp.data_model")

    class _Log:
        def __getattr__(self, name):
            return lambda *a, **k: None
    dm.logger = _Log()
    ag = types.ModuleType("feaapp.app_globals"); ag.DEBUG = False
    sys.modules.update({"feaapp": pkg, "feaapp.data_model": dm, "feaapp.app_globals": ag})
    S = importlib.import_module("feaapp.solver")
    rng = np.random.default_rng(1)
    base = np.array([[0, 0], [1, 0], [1, 0.8], [0, 1.0]]) * 0.3
    worst = 0.0
    for _ in range(5):
        nodes = base + 0.03 * rng.standard_normal((4, 2))
        pairs = [
            (S.ThermalQuadLinear().Ke(nodes, 50., 1., "Enhanced"),
             ThermalQuadLinear().Ke(nodes, 50., 1., "Enhanced")),
            (S._ce_q4(nodes, 7850., 500., 1.), _ce_q4(nodes, 7850., 500., 1.)),
            (S._me_q4(nodes, 7800., .01), _me_q4(nodes, 7800., .01)),
            (S.QuadLinear().Ke(nodes, S._D(210e9, .3, "Plane Stress"), .01, "Enhanced"),
             QuadLinear().Ke(nodes, _D(210e9, .3, "Plane Stress"), .01, "Enhanced")),
        ]
        for a, b in pairs:
            worst = max(worst, float(np.abs(a - b).max() / (np.abs(a).max() or 1)))
    A = np.eye(30) * 5 + np.diag(np.ones(29), 1)
    x1 = S._sparse_lu(csr_matrix(A))(np.ones(30)); x2 = _sparse_lu(csr_matrix(A))(np.ones(30))
    worst = max(worst, float(np.abs(x1 - x2).max()))
    print(f"embedded copies vs {S.__file__}: max relative difference = {worst:.2e}")
    return worst < 1e-12


# ======================================================================================
#  Reporting
# ======================================================================================

def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def fmt(x, nd=3):
    if x != x:
        return "--"
    if x == 0:
        return "0"
    return f"{x:.{nd}g}"


def latex_tables(frows, trows):
    L = ["% ---- Table: factorization benchmark (rows) ----",
         "% N_f & fact dense [s] & fact SuperLU [s] & solve dense [ms] & solve SuperLU [ms] "
         "& storage dense [MB] & storage L+U [MB] & kappa check [s]"]
    for r in frows:
        L.append(f"{r['Nf']} & {fmt(r['fact_dense_s'])} & {fmt(r['fact_sparse_s'])} & "
                 f"{fmt(r['solve_dense_ms'])} & {fmt(r['solve_sparse_ms'])} & "
                 f"{fmt(r['mem_dense_MB'])} & {fmt(r['mem_LU_MB'])} & {fmt(r['cond_check_s'])} \\\\")
    L += ["", "% ---- Table: complete transient runs ----",
          "% analysis & nodes & DOFs & dense time [s] & dense peak [MB] & sparse time [s] & sparse peak [MB]"]
    keys = sorted({(r["physics"], r["nx"], r["ny"]) for r in trows},
                  key=lambda k: (k[0] != "heat", (k[1] + 1) * (k[2] + 1)))
    for k in keys:
        d = next(r for r in trows if (r["physics"], r["nx"], r["ny"]) == k and r["impl"] == "dense")
        s = next(r for r in trows if (r["physics"], r["nx"], r["ny"]) == k and r["impl"] == "sparse")
        L.append(f"{k[0]}, Q4 & {s['nodes']} & {s['dofs']} & {fmt(d['time_s'],2)} & "
                 f"{fmt(d['peak_MB'],3)} & {fmt(s['time_s'],2)} & {fmt(s['peak_MB'],3)} \\\\")
    return "\n".join(L)


def parse_mesh(s):
    a, b = s.lower().split("x")
    return int(a), int(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["all", "factorization", "transient"], default="all")
    ap.add_argument("--quick", action="store_true", help="small sizes only (a few minutes)")
    ap.add_argument("--repeats", type=int, default=3, help="best-of-N repetitions (default 3)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 32, 50, 71, 100],
                    help="nodes per side n of the factorization grids; N_f = n(n-1)")
    ap.add_argument("--cond-limit", type=int, default=5000,
                    help="largest N_f for which the dense condition-number check is run")
    ap.add_argument("--heat-meshes", nargs="+", type=parse_mesh,
                    default=[(10, 30), (20, 60), (50, 100), (100, 200)], metavar="NXxNY")
    ap.add_argument("--solid-meshes", nargs="+", type=parse_mesh,
                    default=[(10, 30), (20, 60), (30, 100), (50, 200)], metavar="NXxNY")
    ap.add_argument("--steps", type=int, default=100, help="time steps of the transient runs")
    ap.add_argument("--dense-limit", type=int, default=7000,
                    help="skip the dense transient run above this many DOFs (memory!)")
    ap.add_argument("--outdir", default="bench_results")
    ap.add_argument("--verify-coffee", metavar="DIR",
                    help="compare the embedded code with feaapp/solver.py in DIR and exit")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        worker_main(a.worker); return
    if a.verify_coffee:
        sys.exit(0 if verify_coffee(a.verify_coffee) else 1)
    if a.quick:
        a.sizes = [10, 20, 32]; a.cond_limit = 1000; a.repeats = 2
        a.heat_meshes = [(10, 30), (20, 60)]; a.solid_meshes = [(10, 30), (20, 60)]
        a.steps = 50

    os.makedirs(a.outdir, exist_ok=True)
    env = environment()
    print("Environment:", json.dumps(env, indent=1))
    json.dump(env, open(os.path.join(a.outdir, "environment.json"), "w"), indent=1)

    frows, trows, extra = [], [], []
    if a.part in ("all", "factorization"):
        print("\nPART A: factorization / solve / storage / condition check")
        frows = part_factorization(a.sizes, a.repeats, a.cond_limit)
        write_csv(os.path.join(a.outdir, "factorization.csv"), frows)
        nc = max([r["n"] for r in frows if r["Nf"] <= a.cond_limit], default=None)
        if nc:
            tt, tl, meth = stationary_solve_demo(nc)
            extra.append(f"Stationary solve via _sparse_solve at n={nc}: total {tt:.3f} s "
                         f"(method: {meth}); SuperLU factorization+solve alone: {tl:.4f} s")
            print("  " + extra[-1])
    if a.part in ("all", "transient"):
        print("\nPART B: complete transient runs (assembly + factorization + steps), "
              f"{a.steps} steps, each case in its own process")
        with tempfile.TemporaryDirectory() as td:
            trows = part_transient(a.heat_meshes, a.solid_meshes, a.steps, a.dense_limit, td)
        write_csv(os.path.join(a.outdir, "transient.csv"), trows)

    tex = latex_tables(frows, trows) if (frows and trows) else ""
    if tex:
        open(os.path.join(a.outdir, "tables.tex"), "w").write(tex)
    with open(os.path.join(a.outdir, "report.txt"), "w") as fh:
        fh.write(json.dumps(env, indent=1) + "\n\n")
        for r in frows:
            fh.write(json.dumps(r) + "\n")
        fh.write("\n")
        for r in trows:
            fh.write(json.dumps(r) + "\n")
        fh.write("\n" + "\n".join(extra) + "\n\n" + tex + "\n")
    print(f"\nResults written to {os.path.abspath(a.outdir)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        traceback.print_exc(); sys.exit(1)