// SPDX-License-Identifier: BSD-3-Clause
// Called instead of the CLI's model writer, while the trained model is intact.
use libsvm_rs::io::load_problem;
use libsvm_rs::predict::{predict_probability, predict_values};
use libsvm_rs::{SvmModel, SvmType};
use std::path::Path;

// Independent %.17g formatting: never trim zeros from the integer part.
fn format_17g(value: f64) -> String {
    assert!(value.is_finite(), "nonfinite driver output");
    let scientific = format!("{value:.16e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    if !(-4..17).contains(&exponent) {
        format!(
            "{}e{exponent:+03}",
            mantissa.trim_end_matches('0').trim_end_matches('.')
        )
    } else {
        let digits = (16 - exponent) as usize;
        let fixed = format!("{value:.digits$}");
        if fixed.contains('.') {
            fixed.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            fixed
        }
    }
}

#[cfg(test)]
mod tests {
    use super::format_17g;

    #[test]
    fn seventeen_digits_round_trip_without_losing_integer_zeros() {
        for value in [
            95859256024578960.0,
            17057511837901330.0,
            1e16,
            1e17,
            0.0,
            -0.0,
            0.1,
            1e-4,
            1e-5,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            -95859256024578960.0,
        ] {
            let text = format_17g(value);
            assert_eq!(
                text.parse::<f64>().unwrap().to_bits(),
                value.to_bits(),
                "{text}"
            );
        }
        assert_eq!(format_17g(95859256024578960.0), "95859256024578960");
        assert_eq!(format_17g(1e17), "1e+17");
    }
}

pub fn save_model(path: &Path, m: &SvmModel) -> Result<(), Box<dyn std::error::Error>> {
    let problem = load_problem(Path::new(&std::env::var("PARITY_DRIVER_DATA")?))?;
    let mut header = vec![m.param.gamma, m.param.coef0];
    header.extend(&m.rho);
    header.extend(&m.prob_a);
    header.extend(&m.prob_b);
    header.extend(&m.prob_density_marks);
    let coefs: Vec<f64> = m.sv_coef.iter().flatten().copied().collect();
    let sv: Vec<f64> = m.sv.iter().flatten().map(|n| n.value).collect();
    let mut integers = vec![
        m.param.svm_type as i32 as f64,
        m.param.kernel_type as i32 as f64,
        m.param.degree as f64,
        m.nr_class as f64,
        m.sv.len() as f64,
    ];
    integers.extend(m.label.iter().map(|&n| n as f64));
    integers.extend(m.n_sv.iter().map(|&n| n as f64));
    for row in &m.sv {
        integers.push(row.len() as f64);
        integers.extend(row.iter().map(|n| n.index as f64));
    }
    let count = if matches!(m.param.svm_type, SvmType::CSvc | SvmType::NuSvc) {
        m.nr_class * (m.nr_class - 1) / 2
    } else {
        1
    };
    let mut values = vec![0.0; count];
    let mut decisions = Vec::new();
    let mut predictions = Vec::new();
    let mut probabilities = Vec::new();
    for row in &problem.instances {
        predictions.push(predict_values(m, row, &mut values));
        decisions.extend(&values);
        if m.has_probability_model() {
            // LIBSVM's SVR probability API returns its plain prediction.
            if matches!(m.param.svm_type, SvmType::EpsilonSvr | SvmType::NuSvr) {
                probabilities.push(*predictions.last().unwrap());
            } else {
                let (label, estimates) =
                    predict_probability(m, row).ok_or("missing probability model")?;
                probabilities.push(label);
                probabilities.extend(estimates);
            }
        }
    }
    let fields = [
        ("header_floats", header),
        ("sv_coef", coefs),
        ("support_vector_values", sv),
        ("labels_counts", integers),
        ("decision_values", decisions),
        ("plain_predictions", predictions),
        ("probabilities", probabilities),
    ];
    let entries: Vec<String> = fields
        .into_iter()
        .map(|(key, values)| {
            let text: Vec<String> = values
                .into_iter()
                .map(|value| {
                    let text = format_17g(value);
                    if text.contains(['.', 'e', 'E']) {
                        text
                    } else {
                        format!("{text}.0")
                    }
                })
                .collect();
            format!("\"{key}\":[{}]", text.join(","))
        })
        .collect();
    std::fs::write(path, format!("{{{}}}\n", entries.join(",")))?;
    Ok(())
}
