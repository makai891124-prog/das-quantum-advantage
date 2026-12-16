"""Pure Python counterexamples; optional --rust path/to/rust_qsim/src/main.rs rechecks pinned functions."""
import argparse
import hashlib
import itertools as it
import subprocess
import tempfile
from pathlib import Path


def greedy(n, edges):
    out = []
    while edges:
        v = max(range(n), key=lambda j: (sum(j in e for e in edges), j))
        out.append(v)
        edges = [e for e in edges if v not in e]
    return out


def optimal(n, edges):
    for r in range(n+1):
        for vertices in it.combinations(range(n), r):
            if all(set(vertices).intersection(e) for e in edges):
                return vertices


def xeb(p, q):
    return len(p)*sum(a*b for a,b in zip(p,q))-1


def rust_check(path):
    raw = path.read_text(encoding='utf8')
    src = raw[raw.index("fn eval_z4_quadratic_gauss_sum"):raw.index("fn run_eagle127_suite")]
    if hashlib.sha256(src.encode()).hexdigest() != '9b95ba7a05263da7fc0a2c55c7bc6f3fa7185301e12a3fd3393e7fb466f7172c':
        raise ValueError("The audited Rust source region has changed; review before rebuilding.")
    prelude = "use std::{thread, sync::atomic::{AtomicUsize, Ordering}};\n"
    test = r'''
fn main() {
    let edges = [(0,1,3),(0,1,4),(0,2,3),(0,2,4),(1,5,6),(2,7,8)];
    assert_eq!(greedy_ccz_vertex_cover(9, &edges), vec![0,8,6]);
    let q = [0u8,1,2,3,1,0,2,2,1];
    let cz = [(0,2),(3,5),(1,7)];
    for z in 0..512usize {
        let out:Vec<u8> = (0..9).map(|i| ((z>>i)&1) as u8).collect();
        let (amp,r) = das_arf_iqp_amplitude(9, &q, &cz, &edges, &out);
        let mut v=[0i32;4];
        for x in 0..512usize {
            let bit = |i:usize| (x>>i)&1;
            let a:usize = (0..9).map(|i| bit(i)*(q[i]+2*out[i]) as usize).sum();
            let b:usize = cz.iter().map(|&(i,j)| bit(i)*bit(j)).sum();
            let c:usize = edges.iter().map(|&(i,j,k)| bit(i)*bit(j)*bit(k)).sum();
            v[(a+2*(b+c))%4]+=1;
        }
        assert_eq!(r,3);
        assert_eq!(amp, ((v[0]-v[2]) as f64/512.0, (v[1]-v[3]) as f64/512.0));
    }
    println!("pinned Rust vs integer histogram: all 512 amplitudes equal");
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/"test.rs"
        exe = p.with_suffix(".exe" if __import__('os').name=='nt' else "")
        p.write_text(prelude+src+test, encoding='utf8')
        subprocess.run(['rustc','--edition=2021',str(p),'-o',str(exe)],cwd=tmp,check=True)
        subprocess.run([str(exe)],cwd=tmp,check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust", type=Path)
    args = parser.parse_args()
    edges = [(0,1,3),(0,1,4),(0,2,3),(0,2,4),(1,5,6),(2,7,8)]
    assert greedy(9,edges) == [0,8,6] and optimal(9,edges) == (1,2)
    p, q = [0.5,0.5,0,0], [0,0,0.5,0.5]
    assert (xeb(p,p),xeb(q,q),xeb(p,q)) == (1,1,-1)
    print("greedy=3 optimum=2; XEB(p,p)=XEB(q,q)=1, XEB(p,q)=-1")
    if args.rust:
        rust_check(args.rust)
