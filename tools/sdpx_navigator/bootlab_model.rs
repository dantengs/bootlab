//! Solve one or more independent BootLab PMPs with the pinned SDPX APIs.
//! No model-specific crossing equations or derivatives live here.
#[allow(dead_code)]
#[path = "../../../benchmarks/audit.rs"]
mod audit;

use num_traits::{One, Zero};
use rayon::prelude::*;
use sdpx_arithmetic::{MpFloat, Scalar};
use sdpx_pmp::{PolynomialMatrix, PolynomialMatrixProgram, Result};
use sdpx_solver::{io::ConfigurablePrintTarget, solver::*};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::{Path, PathBuf}, time::Instant};

type T = MpFloat<8>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    manifests: Vec<PathBuf>,
    envelope: bool,
    threads: u32,
    precision: u32,
    max_iter: u32,
    gap: T,
    inner_gap: Option<T>,
    feasibility: T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    objective: Option<Vec<String>>,
    normalization: Option<Vec<String>>,
    #[serde(rename = "PositiveMatrixWithPrefactorArray", default)]
    matrices: Vec<PolynomialMatrix>,
}

// Hash the ordered JSON parts, independent of scratch paths. Parse decimal
// coefficients directly in SDPX and keep the generator's sampling convention.
fn read(path: &Path) -> Result<(PolynomialMatrixProgram, String)> {
    let mut hash = Sha256::new();
    let mut objective = None;
    let mut normalization = None;
    let mut matrices = Vec::new();
    for name in fs::read_to_string(path)?.split('\0').filter(|s| !s.is_empty()) {
        let raw = fs::read(name)?;
        hash.update((raw.len() as u64).to_be_bytes());
        hash.update(&raw);
        let part: Part = serde_json::from_slice(&raw)?;
        if let Some(v) = part.objective {
            if objective.replace(v).is_some() {
                return Err("duplicate objective".into());
            }
        }
        if let Some(v) = part.normalization {
            if normalization.replace(v).is_some() {
                return Err("duplicate normalization".into());
            }
        }
        matrices.extend(part.matrices);
    }
    let pmp = PolynomialMatrixProgram {
        objective: objective.ok_or("missing objective")?,
        normalization: Some(normalization.ok_or("missing normalization")?),
        matrices,
    };
    Ok((pmp, format!("{:x}", hash.finalize())))
}

fn sample(path: &Path) -> Result<(SampledJsonProblem<T>, usize, String, usize)> {
    let (pmp, sha256) = read(path)?;
    let norm = pmp.normalization::<T>()?;
    let blocks = pmp.matrices.par_iter()
        .map(|matrix| matrix.sample(&norm, false)).collect::<Result<Vec<_>>>()?;
    let count = blocks.len();
    Ok((sampled_from_numeric(&norm, blocks)?, norm.pivot, sha256, count))
}

// Evaluate the perturbed Lagrangian at the *same* primal-dual optimum.
// Include the offset, RHS, normalization, and changing sampled Gram factors.
// Never difference entries from different coordinates or cone layouts.
fn panels(center: &JsonProblem<T>, pivot: usize, sol: &DefaultSolution<T>,
          paths: &[PathBuf]) -> Result<Vec<serde_json::Value>> {
    let mut out = Vec::new();
    for path in paths {
        let (data, k, sha256, _) = sample(path)?;
        let p = data.problem;
        let shape = |b: &SampledBlock<T>| {
            (b.row_start, b.column_start, b.dim, b.basis_rows, b.basis_cols)
        };
        if k != pivot || p.cones != center.cones || p.q.len() != center.q.len()
            || p.b.len() != center.b.len()
            || !p.sampled.iter().map(shape).eq(center.sampled.iter().map(shape))
        {
            return Err("changed pivot/layout in envelope stencil; use solved differences".into());
        }
        let mut ax_b: Vec<_> = p.b.iter().map(|&v| -v).collect();
        let mut work = vec![T::zero(); p.q.len()];
        p.accumulate_products(&mut ax_b, &mut work, &sol.x, &sol.z);
        let value = data.objective_constant + T::dot_slices(&p.q, &sol.x)
            + T::dot_slices(&sol.z, &ax_b);
        if !value.is_finite() {
            return Err("nonfinite Lagrangian".into());
        }
        out.push(json!({"manifest":path, "pmp_sha256":sha256, "lagrangian":value}));
    }
    Ok(out)
}

fn solve(req: &Request, path: &Path, stencil: &[PathBuf]) -> Result<bool> {
    let start = Instant::now();
    let (mut data, pivot, sha256, count) = sample(path)?;
    let p = &mut data.problem;
    p.settings.kkt_form = "condensed".into();
    p.settings.max_threads = req.threads;
    p.settings.max_iter = req.max_iter;
    p.settings.tol_gap_abs = req.gap;
    p.settings.tol_gap_rel = T::zero();
    p.settings.tol_feas = req.feasibility;
    let mut inner = p.settings.clone();
    inner.tol_gap_abs = req.inner_gap.unwrap_or(req.gap);
    // SDPX stops on relative residuals. Also require the absolute residuals
    // in the original sampled equations below.
    let scale = p.q.iter().chain(&p.b).fold(T::zero(), |a, &v| a.max(v.abs()));
    inner.tol_feas = req.feasibility / (T::one() + scale);
    let load_s = start.elapsed().as_secs_f64();
    let mut attempts = Vec::new();
    let mut solver;
    let mut report;
    let mut ok;
    loop {
        solver = DefaultSolver::new_sampled(
            &p.P, &p.q, &p.A, &p.b, &p.cones, p.sampled.clone(), inner.clone())?;
        solver.print_to_stream(Box::new(std::io::stderr()));
        solver.solve();
        let s = &solver.solution;
        report = audit::audit(p, s, data.objective_constant)?;
        ok = report["accepted"] == true;
        if ok {
            for key in ["primal_abs", "dual_abs"] {
                let r: T = serde_json::from_value(report["residuals"][key].clone())?;
                ok &= r.is_finite() && r >= T::zero() && r <= req.feasibility;
            }
        }
        report["accepted"] = json!(ok);
        report["status"] = json!(s.status.to_string());
        attempts.push(json!({"iterations":s.iterations, "status":s.status.to_string(),
            "gap":inner.tol_gap_abs, "feasibility":inner.tol_feas, "accepted":ok,
            "residuals":report["residuals"]}));
        if ok || s.status != SolverStatus::Solved || attempts.len() >= 2 {
            break;
        }
        // A scaled stop need not pass the original complementarity test.
        // One fresh, tighter solve. The original acceptance limits never change.
        let factor: T = "1e-4".parse().map_err(|_| "invalid retry scale")?;
        inner.tol_gap_abs *= factor;
        inner.tol_feas *= factor;
    }
    let solve_s = start.elapsed().as_secs_f64() - load_s;
    report["attempts"] = json!(attempts);
    if ok && !stencil.is_empty() {
        report["panels"] = json!(panels(p, pivot, &solver.solution, stencil)?);
    }
    report["input"] = json!({
        "manifest":path, "pmp_sha256":sha256, "blocks":count, "pivot":pivot,
        "objective_offset":data.objective_constant, "equalities":data.num_equalities,
        "variables":p.q.len(), "rows":p.b.len(), "precision":T::precision_bits(),
        "gap":req.gap, "feasibility":req.feasibility,
        "threads":req.threads, "max_iter":req.max_iter,
    });
    report["seconds"] = json!({"load":load_s,"solve":solve_s,"total":start.elapsed().as_secs_f64()});
    println!("{report}");
    Ok(ok)
}

fn main() -> Result<()> {
    let req: Request = serde_json::from_reader(std::io::stdin().lock())?;
    if req.threads == 0 || req.max_iter == 0 || req.manifests.is_empty()
        || req.precision as usize != T::precision_bits() as usize
        || [req.gap, req.feasibility].iter().any(|v| !v.is_finite() || *v <= T::zero())
        || req.inner_gap.is_some_and(|t| !t.is_finite() || t <= T::zero() || t > req.gap)
    {
        return Err("invalid settings or precision does not match this binary".into());
    }
    rayon::ThreadPoolBuilder::new().num_threads(req.threads as usize).build_global()?;
    let (points, stencil) = if req.envelope {
        if req.manifests.len() < 3 || req.manifests.len() % 2 == 0 {
            return Err("expected a center followed by pairs of perturbations".into());
        }
        req.manifests.split_at(1)
    } else {
        req.manifests.split_at(req.manifests.len())
    };
    for path in points {
        if !solve(&req, path, stencil)? {
            return Err("SDPX solution failed the original-scale audit".into());
        }
    }
    Ok(())
}
