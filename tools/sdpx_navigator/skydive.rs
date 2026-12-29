//! BootLab's Linux single-node bridge. Keep one anchor per generator process.
//! Only the 512-bit sampled values are needed. SDPB reads its usual JSON
//! members from a sealed archive passed by the driver over a Unix socket.
use crate::{jet::Field, Model, Options, Result};
use num_traits::{One, Zero};
use rayon::prelude::*;
use rustix::fs::{fcntl_add_seals, memfd_create, MemfdFlags, SealFlags};
use sdpx_arithmetic::{Bits512 as S, Scalar};
use sdpx_pmp::{Normalization, SampledColumns};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufRead, Write},
    os::fd::AsRawFd,
    time::Instant,
};

const N: usize = 1493;
const M: usize = 14404;
const EQ: usize = 146;
const BLOCKS: usize = 34;

#[derive(Serialize)]
struct Control {
    num_blocks: usize,
    command: &'static str,
}

#[derive(Serialize)]
struct Objectives<'a> {
    constant: S,
    b: &'a [S],
}

#[derive(Serialize)]
struct Data<'a> {
    bilinear_bases_even: Vec<Vec<&'a S>>,
    bilinear_bases_odd: Vec<Vec<&'a S>>,
    c: &'a [S],
    #[serde(rename = "B")]
    rows: Vec<Vec<&'a S>>,
}

struct Member {
    name: String,
    bytes: Vec<u8>,
    digest: String,
}

fn member(name: String, value: impl Serialize) -> Result<Member> {
    let mut bytes = serde_json::to_vec(&value)?;
    bytes.push(b'\n');
    let digest = format!("{:x}", Sha256::digest(&bytes));
    Ok(Member {
        name,
        bytes,
        digest,
    })
}

// SampledColumns is SDPX's native, already pivoted block representation.
// Go straight to SDPB without building a global CSC matrix or PSD rows.
fn block(i: usize, b: &SampledColumns<S>) -> Result<Member> {
    let (d, k) = (b.dim, b.points);
    let count = d * (d + 1) / 2 * k;
    if d == 0
        || k == 0
        || b.width != EQ
        || b.b.len() != count
        || b.c.len() != count
        || b.c.iter().any(|x| !x.is_finite())
    {
        return Err("invalid sampled block dimensions or cost".into());
    }
    let mut bases = [vec![], vec![]];
    for (parity, rows) in bases.iter_mut().enumerate() {
        let h = (k + 1 - parity) / 2;
        let basis = &b.bases[parity];
        if basis.len() != h * k || basis.iter().any(|x| !x.is_finite()) {
            return Err("invalid sampled basis".into());
        }
        *rows = (0..h)
            .map(|r| basis[r..].iter().step_by(h).collect())
            .collect();
    }
    let [even, odd] = bases;
    let zero = S::zero();
    let mut rows = Vec::with_capacity(count);
    for entries in &b.b {
        let mut dense = vec![&zero; EQ];
        let mut next = 0;
        for (r, v) in entries {
            if *r < next || *r >= EQ || !v.is_finite() {
                return Err("invalid sparse B row".into());
            }
            dense[*r] = v;
            next = *r + 1;
        }
        rows.push(dense);
    }
    member(
        format!("block_data_{i}.json"),
        Data {
            bilinear_bases_even: even,
            bilinear_bases_odd: odd,
            c: &b.c,
            rows,
        },
    )
}

fn members(obj: &Normalization<S>, blocks: &[SampledColumns<S>]) -> Result<(Vec<Member>, String)> {
    if obj.pivot != 119
        || obj.rhs.len() != EQ
        || blocks.len() != BLOCKS
        || blocks.iter().map(|b| b.c.len()).sum::<usize>() != N
        || !obj.constant.is_finite()
        || obj.rhs.iter().any(|x| !x.is_finite())
    {
        return Err("unexpected sampled O(2) problem".into());
    }
    let mut files = vec![
        member(
            "control.json".into(),
            Control {
                num_blocks: BLOCKS,
                command: "SDPX navigator sampled data",
            },
        )?,
        member(
            "objectives.json".into(),
            Objectives {
                constant: obj.constant,
                b: &obj.rhs,
            },
        )?,
    ];
    // Dimensions and ordered basis values fix the implicit cone layout.
    // Use SDPX's canonical binary representation for the layout digest only.
    let mut layout = Sha256::new();
    let mut wire = vec![0; S::wire_size().ok_or("missing SDPX wire format")?];
    let mut rows = EQ;
    for (i, b) in blocks.iter().enumerate() {
        let info = member(
            format!("block_info_{i}.json"),
            json!({"dim":b.dim, "num_points":b.points}),
        )?;
        layout.update(&info.bytes);
        files.push(info);
        for (parity, basis) in b.bases.iter().enumerate() {
            let side = b.dim * ((b.points + 1 - parity) / 2);
            rows += side * (side + 1) / 2;
            for x in basis {
                if !x.write_wire(&mut wire) {
                    return Err("invalid basis number".into());
                }
                layout.update(&wire);
            }
        }
    }
    if rows != M {
        return Err("unexpected implicit cone dimensions".into());
    }
    let data = blocks
        .par_iter()
        .enumerate()
        .map(|(i, b)| block(i, b))
        .collect::<Result<Vec<_>>>()?;
    files.extend(data);
    Ok((files, format!("{:x}", layout.finalize())))
}

fn archive(files: &[Member]) -> Result<File> {
    let fd = memfd_create(
        "bootlab-o2",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )?;
    let mut out = tar::Builder::new(File::from(fd));
    for member in files {
        let mut h = tar::Header::new_ustar();
        h.set_mode(0o400);
        h.set_size(member.bytes.len() as u64);
        h.set_cksum();
        out.append_data(&mut h, &member.name, member.bytes.as_slice())?;
    }
    let file = out.into_inner()?;
    fcntl_add_seals(
        &file,
        SealFlags::GROW | SealFlags::SHRINK | SealFlags::WRITE | SealFlags::SEAL,
    )?;
    Ok(file)
}

pub fn serve(opts: Options) -> Result<()> {
    if opts.bits != 512
        || opts.cfg.lambda != 11
        || opts.cfg.vector_only
        || opts.nodes != 0
        || opts.cascade
        || opts.out.is_some()
        || opts.point.is_some()
        || !opts.export.is_empty()
    {
        return Err(
            "skydive needs mixed O(2), Lambda 11, 512 bits, direct recursion and no exports".into(),
        );
    }
    let start = Instant::now();
    let mut model = Model::<S, S>::new(opts.cfg, 0);
    drop(model.values(opts.cfg.probes().0.map(S::f))?);
    if model.pivot != 119 {
        return Err("unexpected normalization pivot".into());
    }
    let mut setup_s = start.elapsed().as_secs_f64();
    // The owner is kept alive across the blocking read. The driver opens
    // its own read-only descriptor before issuing another request.
    let mut owner = None;
    for (index, line) in io::stdin().lock().lines().enumerate() {
        drop(owner.take());
        let point: [S; 2] = serde_json::from_str(&line?)?;
        if !(S::f(0.5) < point[0] && point[0] < point[1] && point[1] < S::i(3))
            || point[1] - point[0] == S::one()
        {
            return Err("point outside mixed O(2) domain".into());
        }
        let t = Instant::now();
        let (obj, blocks) = model.values(point)?;
        let build_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (files, layout) = members(&obj, &blocks)?;
        let convert_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let file = archive(&files)?;
        let memory_s = t.elapsed().as_secs_f64();
        let hashes: BTreeMap<_, _> = files.iter().map(|f| (&f.name, &f.digest)).collect();
        let receipt = json!({
            "schema":"sdpx-o2-memfd/1","index":index,"point":point,"precision":512,"lambda":11,
            "sigma_anchor":opts.cfg.probes().0,"piv":model.pivot,"objective_offset":obj.constant,
            "fd":file.as_raw_fd(),"size":file.metadata()?.len(),"layout":layout,"files":hashes,
            "setup_s":setup_s,"build_s":build_s,"convert_s":convert_s,"memory_s":memory_s,
        });
        owner = Some(file);
        println!("{receipt}");
        io::stdout().flush()?;
        setup_s = 0.;
    }
    Ok(())
}
