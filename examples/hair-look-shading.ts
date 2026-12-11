// Hair shading for the hair viewer (STE-3657): a Marschner-style fibre model with a dual-scattering approximation of
// multiple scattering, written for this page from the published papers (no code or shaders from any other source):
// - Marschner, Jensen, Cammarano, Worley and Hanrahan 2003, "Light Scattering from Human Hair Fibers": the R, TT and
//   TRT lobes, each a longitudinal Gaussian M_p(θ_h) shifted by α_p, times an azimuthal N_p(φ).
// - Zinke, Yuksel, Weber and Keyser 2008, "Dual Scattering Approximation for Fast Multiple Scattering in Hair": global
//   (forward-scattered, through the hair towards the light) and local (back-scattered, around the point) multiple
//   scattering, with the shading of its Figure 6 pseudo-code.
//
// What is this page's own (2026-12-10), so a reader knows what is approximated:
// - The azimuthal terms are analytic, not Marschner's tabulated N_p: R is a cos(φ/2) lobe times Schlick's Fresnel; TT a
//   Gaussian around φ = π (forward) times (1 − F)² and the fibre's absorption over 1/cos θ_d diameters; TRT a broad lobe
//   plus a glint lobe near ±35°, times (1 − F)² · 0.2 (internal reflection) and absorption over 2/cos θ_d. Each integrates over φ to its energy.
// - The fibre colour is its transmittance through one diameter at normal incidence, per channel (`fibre`).
// - Zinke's average attenuations ā_f, ā_b (their Eq. 6 and its backward twin) are integrated numerically at startup from
//   the same N_p (HairLobes.precompute) and averaged over θ with cos θ weight, so each is one number per channel, not a
//   table over θ; A_b, Δ_b and σ_b follow their Eqs. 11–17 from those. N^G (their Eq. 25) is likewise a constant a lobe.
// - The number of hairs n between a point and the light, the direct fraction and T_f come from a light-space hair depth
//   map (hair-look-strands.ts): n = depth into the hair × density, direct fraction (1 − coverage)^n, as an opacity-map
//   approximation (Yuksel and Keyser 2008, deep opacity maps), with one layer.

import { abs, acos, asin, clamp, cos, dot, exp, float, max, pow, sqrt, uniform, vec3 } from 'three/tsl';
import { Vector3 } from 'three/webgpu';
import type * as THREE from 'three/webgpu';

type F = THREE.Node<'float'>;
type V = THREE.Node<'vec3'>;
export type RGB = [number, number, number];

/** Hair colour presets: each channel's transmittance through one fibre diameter at normal incidence. */
export const HAIR_COLOURS: Record<string, { label: string; fibre: RGB }> = {
  black: { label: 'Black', fibre: [0.045, 0.038, 0.033] },
  brown: { label: 'Brown', fibre: [0.42, 0.25, 0.13] },
  auburn: { label: 'Auburn', fibre: [0.62, 0.24, 0.1] },
  blonde: { label: 'Blonde', fibre: [0.86, 0.7, 0.48] },
};

/**
 * The fibre's lobe parameters (Marschner 2003 Table 1's ranges): shift α_R and width β_R in degrees, index of refraction;
 * this page's TT width (rad), glint share and TRT's internal reflection (one number for Fresnel at the back wall,
 * averaged over where light enters the fibre: larger than at normal incidence), and Zinke's density factors.
 */
export const LOBE = { shiftDeg: -6, widthDeg: 7, eta: 1.55, ttWidth: 0.38, glint: 0.35, internal: 0.2, df: 0.7, db: 0.7 } as const;
const RAD = Math.PI / 180;
const aR = LOBE.shiftDeg * RAD, aTT = -aR / 2, aTRT = (-3 * aR) / 2;
const bR = LOBE.widthDeg * RAD, bTT = bR / 2, bTRT = 2 * bR;
const F0 = ((LOBE.eta - 1) / (LOBE.eta + 1)) ** 2;

// ---- the azimuthal terms, in plain numbers (startup integration) and as nodes (the shader), kept side by side ----
const fresnelN = (c: number) => F0 + (1 - F0) * (1 - Math.max(0, Math.min(1, c))) ** 5;
const gaussN = (x: number, w: number) => Math.exp(-(x * x) / (2 * w * w)) / (w * Math.sqrt(2 * Math.PI));
/** N_R, N_TT and N_TRT at azimuth φ ∈ [0, π] and cos θ_d, for one channel's fibre transmittance `c`. */
function lobesN(phi: number, cosD: number, c: number): [number, number, number] {
  const f = fresnelN(cosD * Math.cos(phi / 2));
  const fd = fresnelN(cosD);
  const nR = 0.25 * Math.cos(phi / 2) * f;
  const tt = c ** (1 / Math.max(cosD, 0.05));
  const nTT = (1 - fd) ** 2 * tt * gaussN(Math.PI - phi, LOBE.ttWidth);
  const trt = c ** (2 / Math.max(cosD, 0.05));
  const nTRT = (1 - fd) ** 2 * LOBE.internal * trt * ((1 - LOBE.glint) / (2 * Math.PI) + LOBE.glint * 0.5 * gaussN(phi - 35 * RAD, 0.18));
  return [nR, nTT, nTRT];
}

/** What the shader needs from the startup integration, per channel. */
export interface DualTerms { af: RGB; ab: RGB; Ab: RGB; deltaB: RGB; sigmaB: RGB; betaF: number; nG: [RGB, RGB, RGB] }

/**
 * Zinke 2008's averages for fibre transmittance `fibre`, integrated numerically over φ (the front or back half) and
 * averaged over θ_d with cos θ_d weight: ā_f, ā_b (Eq. 6), then A_b (Eqs. 11, 13, 14), Δ_b (Eq. 16), σ_b (Eq. 17), and
 * N^G per lobe (Eq. 25, at θ_d = 0).
 */
export function dualTerms(fibre: RGB): DualTerms {
  const steps = 96, thetas = 24;
  const out: DualTerms = { af: [0, 0, 0], ab: [0, 0, 0], Ab: [0, 0, 0], deltaB: [0, 0, 0], sigmaB: [0, 0, 0], betaF: bTT, nG: [[0, 0, 0], [0, 0, 0], [0, 0, 0]] };
  for (let ch = 0; ch < 3; ch++) {
    let af = 0, ab = 0, wsum = 0, wR = 0, wTRT = 0;
    for (let t = 0; t < thetas; t++) {
      const theta = ((t + 0.5) / thetas - 0.5) * Math.PI * 0.98;
      const cosD = Math.cos(theta), w = cosD;
      let front = 0, back = 0;
      for (let s = 0; s < steps; s++) {
        const phi = ((s + 0.5) / steps) * Math.PI, dphi = Math.PI / steps;
        // Both signs of φ: the lobes are symmetric, so twice the half-range integral
        const [r, tt, trt] = lobesN(phi, cosD, fibre[ch]);
        const sum = 2 * (r + tt + trt) * dphi;
        if (phi > Math.PI / 2) front += sum; else { back += sum; wR += w * 2 * r * dphi; wTRT += w * 2 * trt * dphi; }
      }
      af += w * front; ab += w * back; wsum += w;
    }
    af /= wsum; ab /= wsum;
    const af2 = af * af, one = 1 - af2;
    const A1 = (ab * af2) / one, A3 = (ab ** 3 * af2) / one ** 3;
    const alphaB = (wR * aR + wTRT * aTRT) / Math.max(wR + wTRT, 1e-9);
    const betaB = Math.sqrt((wR * bR * bR + wTRT * bTRT * bTRT) / Math.max(wR + wTRT, 1e-9));
    out.af[ch] = af; out.ab[ch] = ab; out.Ab[ch] = A1 + A3;
    out.deltaB[ch] = alphaB * (1 - (2 * ab * ab) / one ** 2) + aTT * ((2 * one ** 2 + 4 * af2 * ab * ab) / one ** 3);
    out.sigmaB[ch] = ((1 + 0.7 * af2) * (ab * Math.sqrt(2 * bTT * bTT + betaB * betaB) + ab ** 3 * Math.sqrt(2 * bTT * bTT + 3 * betaB * betaB))) / (ab + ab ** 3 * (2 * bTT + 3 * betaB));
    // N^G: the lobes averaged over the front half (1/π ∫), at θ_d = 0
    const g: [number, number, number] = [0, 0, 0];
    for (let s = 0; s < steps; s++) {
      const phi = Math.PI / 2 + ((s + 0.5) / steps) * (Math.PI / 2);
      lobesN(phi, 1, fibre[ch]).forEach((v, p) => { g[p] += (2 * v * (Math.PI / 2 / steps)) / Math.PI; });
    }
    for (let p = 0; p < 3; p++) out.nG[p][ch] = g[p];
  }
  return out;
}

/** The uniforms a colour preset sets (`load` puts a preset's startup terms in them). */
export function hairUniforms() {
  const v3 = () => uniform(new Vector3());
  const u = { fibre: v3(), af: v3(), Ab: v3(), deltaB: v3(), sigmaB: v3(), nGR: v3(), nGTT: v3(), nGTRT: v3() };
  const terms = new Map<string, DualTerms>();
  return {
    ...u,
    /** Load preset `name` (its terms are integrated once, the first time it is loaded). */
    load(name: string) {
      const fibre = HAIR_COLOURS[name].fibre;
      let d = terms.get(name);
      if (!d) { d = dualTerms(fibre); terms.set(name, d); }
      u.fibre.value.set(...fibre); u.af.value.set(...d.af); u.Ab.value.set(...d.Ab); u.deltaB.value.set(...d.deltaB); u.sigmaB.value.set(...d.sigmaB);
      u.nGR.value.set(...d.nG[0]); u.nGTT.value.set(...d.nG[1]); u.nGTRT.value.set(...d.nG[2]);
      return d;
    },
  };
}
export type HairUniforms = ReturnType<typeof hairUniforms>;

const gauss = <T extends F | V>(x: T, variance: F | V | number): T => exp((x as V).mul((x as V)).negate().div(float(2).mul(variance as F))).div(sqrt(float(2 * Math.PI).mul(variance as F))) as unknown as T;
const fresnel = (c: F): F => float(F0).add(float(1 - F0).mul(pow(float(1).sub(clamp(c, 0, 1)), 5)));

/** What one hair fragment is shaded from (all directions unit, in one space). */
export interface HairShadeInput {
  /** Tangent, root to tip; to the light; to the eye. */
  T: V; L: V; E: V;
  /** The fibre transmittance here (the preset's, varied root to tip). */
  fibre: V;
  /** Direct fraction Ψ (light reaching the point past no hair), and n, the hairs between it and the light. */
  direct: F; n: F;
}

/**
 * Radiance scattered towards the eye per unit light radiance: Zinke 2008's Figure 6 shading, (F_direct + F_scatter)
 * cos θ_i, with this page's Marschner lobes.
 */
export function shadeHair(u: HairUniforms, i: HairShadeInput): V {
  const sinI = clamp(dot(i.T, i.L), -1, 1), sinO = clamp(dot(i.T, i.E), -1, 1);
  const thI = asin(sinI), thO = asin(sinO);
  const thH = thI.add(thO).mul(0.5), thD = thO.sub(thI).mul(0.5);
  const cosD = max(cos(thD), 0.05), cos2 = cosD.mul(cosD);
  const lp = i.L.sub(i.T.mul(sinI)), ep = i.E.sub(i.T.mul(sinO));
  const cosPhi = clamp(dot(lp, ep).div(sqrt(dot(lp, lp).mul(dot(ep, ep))).add(1e-6)), -1, 1);
  const phi = acos(cosPhi);
  const half = cos(phi.mul(0.5));
  const nR = half.mul(0.25).mul(fresnel(cosD.mul(half)));
  const fd = fresnel(cosD), t2 = float(1).sub(fd).mul(float(1).sub(fd));
  const tt = pow(i.fibre, vec3(float(1).div(cosD)));
  const nTT = tt.mul(t2.mul(gauss(float(Math.PI).sub(phi), LOBE.ttWidth ** 2)));
  const trt = pow(i.fibre, vec3(float(2).div(cosD)));
  const glint = float((1 - LOBE.glint) / (2 * Math.PI)).add(gauss(abs(phi).sub(35 * RAD), 0.18 ** 2).mul(LOBE.glint * 0.5));
  const nTRT = trt.mul(t2.mul(LOBE.internal).mul(glint));
  const M = (alpha: number, variance: F | number) => gauss(thH.sub(alpha), variance);
  const fs = nTT.mul(M(aTT, bTT * bTT)).add(nTRT.mul(M(aTRT, bTRT * bTRT))).add(vec3(nR.mul(M(aR, bR * bR)))).div(cos2);
  const sigmaF2 = i.n.mul(bTT * bTT);
  const fback = (extra: F | number) => u.Ab.mul(2).mul(gauss(vec3(thH).sub(u.deltaB), u.sigmaB.mul(u.sigmaB).add(extra))).div(cos2.mul(Math.PI));
  const fsG = u.nGR.mul(M(aR, sigmaF2.add(bR * bR))).add(u.nGTT.mul(M(aTT, sigmaF2.add(bTT * bTT)))).add(u.nGTRT.mul(M(aTRT, sigmaF2.add(bTRT * bTRT)))).div(cos2);
  const fDirect = fs.add(fback(0).mul(LOBE.db)).mul(i.direct);
  // T_f: 1 where the light arrives directly, d_f ā_f^n through n hairs (Zinke's Eq. 5)
  const scattered = float(1).sub(i.direct).mul(LOBE.df).mul(pow(u.af, vec3(i.n)));
  const fScatter = scattered.mul(LOBE.df).mul(fsG.add(fback(sigmaF2).mul(Math.PI * LOBE.db)));
  return fDirect.add(fScatter).mul(cos(thI));
}
