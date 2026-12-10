//! The little linear algebra the learners need.

/// Solves `a x = b` for a symmetric positive definite `a`, by Cholesky
/// factorisation. `a` is given as rows; only its lower triangle is read.
pub(crate) fn solve<R: AsRef<[f64]>>(a: &[R], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    debug_assert_eq!(a.len(), n);
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        let row = a[i].as_ref();
        for j in 0..=i {
            let sum = row[j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            l[i * n + j] = if i == j {
                sum.max(1e-12).sqrt()
            } else {
                sum / l[j * n + j]
            };
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        y[i] = (b[i] - (0..i).map(|k| l[i * n + k] * y[k]).sum::<f64>()) / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[i] = (y[i] - (i + 1..n).map(|k| l[k * n + i] * x[k]).sum::<f64>()) / l[i * n + i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_linear_systems() {
        let a = [[4.0, 2.0, 0.0], [2.0, 3.0, 0.0], [0.0, 0.0, 1.0]];
        let x = solve(&a, &[2.0, 1.0, 3.0]);
        assert!((x[0] - 0.5).abs() < 1e-12, "{x:?}");
        assert!(x[1].abs() < 1e-12, "{x:?}");
        assert!((x[2] - 3.0).abs() < 1e-12, "{x:?}");
    }
}
