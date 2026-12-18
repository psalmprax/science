//! Optional CPU kernel for apedp_dyn.lab.design. No external dependencies.

/// # Safety
/// The caller supplies aligned, non-overlapping f64 buffers for row-major
/// predictions (rows * rivals), costs (rows), and writable scores (rows).
#[no_mangle]
pub unsafe extern "C" fn lab_disagreement_v1(
    predictions: *const f64,
    costs: *const f64,
    rows: usize,
    rivals: usize,
    scores: *mut f64,
) -> i32 {
    let Some(length) = rows.checked_mul(rivals) else {
        return 1;
    };
    if rivals < 2
        || predictions.is_null()
        || costs.is_null()
        || scores.is_null()
        || length > (isize::MAX as usize) / size_of::<f64>()
    {
        return 1;
    }
    let input = unsafe { std::slice::from_raw_parts(predictions, length) };
    let prices = unsafe { std::slice::from_raw_parts(costs, rows) };
    let output = unsafe { std::slice::from_raw_parts_mut(scores, rows) };
    let factor = (2.0 / (rivals - 1) as f64).sqrt();
    for ((row, cost), result) in input.chunks_exact(rivals).zip(prices).zip(output) {
        let shift = row[0];
        let center = row.iter().map(|x| x - shift).sum::<f64>() / rivals as f64;
        let scale = factor / cost.sqrt();
        *result = row
            .iter()
            .map(|x| {
                let z = ((x - shift) - center) * scale;
                z * z
            })
            .sum();
    }
    0
}
