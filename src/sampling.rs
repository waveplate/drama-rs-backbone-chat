use anyhow::{bail, Result};

pub struct Sampler { state: u64 }

impl Sampler {
    pub fn new(seed: u64) -> Self { Self { state: seed } }

    fn uniform(&mut self) -> f64 {
        // SplitMix64; convert 53 high bits to a value strictly between 0 and 1.
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    pub fn select(&mut self, logits: &[f32], temperature: f32, top_k: usize, top_p: f32) -> Result<u32> {
        if logits.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
            bail!("non-finite model logits; stopping instead of sampling invalid output");
        }
        let mut candidates: Vec<(usize, f32)> = logits.iter().copied().enumerate()
            .filter(|(_, v)| v.is_finite()).collect();
        if candidates.is_empty() { bail!("model has no finite, allowed token logits"); }
        let order = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if temperature == 0.0 {
            return Ok(candidates.iter().min_by(|a, b| order(a, b)).unwrap().0 as u32);
        }
        if top_k > 0 && top_k < candidates.len() {
            candidates.select_nth_unstable_by(top_k, order);
            candidates.truncate(top_k);
        }
        candidates.sort_unstable_by(order);
        let max = candidates[0].1 as f64;
        let mut probabilities: Vec<f64> = candidates.iter()
            .map(|(_, v)| ((*v as f64 - max) / temperature as f64).exp()).collect();
        let total: f64 = probabilities.iter().sum();
        let mut cumulative = 0.0;
        let mut keep = probabilities.len();
        for (i, p) in probabilities.iter().enumerate() {
            cumulative += p / total;
            if cumulative >= top_p as f64 { keep = i + 1; break; }
        }
        probabilities.truncate(keep);
        let draw = self.uniform() * probabilities.iter().sum::<f64>();
        let mut cumulative = 0.0;
        for (i, p) in probabilities.iter().enumerate() {
            cumulative += p;
            if draw < cumulative { return Ok(candidates[i].0 as u32); }
        }
        Ok(candidates[keep - 1].0 as u32)
    }
}
