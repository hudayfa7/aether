#[test]
fn gen_sampler_golden_scratch() {
    let grid = free_grid(100, 0.2);
    let drone = [0.0_f32, 0.0, 0.0];
    let radius = 8.0_f32;

    let mut rng = Pcg32::new(42);
    let eight = sample_candidates(&grid, drone, 8, radius, &mut rng);
    println!("LEN8 = {}", eight.len());
    let bits: Vec<u32> = eight.iter().flatten().map(|v| v.to_bits()).collect();
    println!("BITS24 = {:?}", bits);
    println!("PROBE8 = {}", rng.next_u32());

    let mut rng2 = Pcg32::new(42);
    let five_hundred = sample_candidates(&grid, drone, 500, radius, &mut rng2);
    println!("LEN500 = {}", five_hundred.len());
    println!("PROBE500 = {}", rng2.next_u32());
}
