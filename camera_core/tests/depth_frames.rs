//! Properties of a z16 depth frame: it parses exactly the buffers whose length is two
//! bytes for each pixel of its size, for every size a header can carry, and each pixel's
//! sample is the little-endian pair of bytes at the pixel, the same one the samples give
//! row by row, with none for a pixel outside the frame.

use camera_core::encoding::DepthFrame;
use hegel::TestCase;
use hegel::generators::{self as gs, PrintableGenerator};

/// The longest side of a drawn frame, in pixels.
const MAX_SIDE: u32 = 32;

/// The bytes of one z16 sample.
const SAMPLE_BYTES: usize = 2;

/// The most bytes a drawn buffer misses or passes its frame's length by.
const MAX_LENGTH_OFFSET: usize = 3;

/// Frame sides from none to [`MAX_SIDE`].
fn sides() -> impl PrintableGenerator<u32> {
    gs::integers::<u32>().max_value(MAX_SIDE)
}

/// The length in bytes of a z16 frame `width` by `height` pixels, in a type that holds
/// every size a header can carry.
fn frame_length(width: u32, height: u32) -> u128 {
    u128::from(width) * u128::from(height) * SAMPLE_BYTES as u128
}

#[hegel::test]
fn a_frame_parses_exactly_when_its_length_is_its_sizes(tc: TestCase) {
    let (width, height) = (tc.draw(sides()), tc.draw(sides()));
    let exact = width as usize * height as usize * SAMPLE_BYTES;
    let offset = tc.draw(gs::integers::<usize>().max_value(MAX_LENGTH_OFFSET));
    let length = if tc.draw(gs::booleans()) {
        exact + offset
    } else {
        exact.saturating_sub(offset)
    };
    let bytes = vec![0; length];
    let parsed = DepthFrame::parse(&bytes, width, height);
    assert_eq!(
        parsed.is_ok(),
        length == exact,
        "{length} bytes as {width}x{height}"
    );
}

#[hegel::test]
#[hegel::explicit_test_case(width = 2_147_483_649_u32, height = 4_294_967_295_u32, bytes = Vec::<u8>::new())]
#[hegel::explicit_test_case(width = 4_294_836_226_u32, height = 2_147_549_185_u32, bytes = vec![0_u8; 4])]
fn no_size_a_header_carries_overflows_the_length_check(tc: TestCase) {
    let width: u32 = tc.draw(gs::integers());
    let height: u32 = tc.draw(gs::integers());
    let bytes: Vec<u8> = tc.draw(gs::vecs(gs::integers()).max_size(MAX_LENGTH_OFFSET));
    let parsed = DepthFrame::parse(&bytes, width, height);
    assert_eq!(
        parsed.is_ok(),
        bytes.len() as u128 == frame_length(width, height),
        "{} bytes as {width}x{height}",
        bytes.len()
    );
}

#[hegel::test]
fn each_sample_is_the_little_endian_pair_at_its_pixel(tc: TestCase) {
    let (width, height) = (tc.draw(sides()), tc.draw(sides()));
    let length = width as usize * height as usize * SAMPLE_BYTES;
    let bytes: Vec<u8> = tc.draw(gs::vecs(gs::integers()).min_size(length).max_size(length));
    let frame = DepthFrame::parse(&bytes, width, height).expect("a frame of its size");
    let samples: Vec<u16> = frame.samples().collect();
    let pairs: Vec<u16> = bytes
        .as_chunks::<SAMPLE_BYTES>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect();
    assert_eq!(samples, pairs);
    let row_by_row = (0..height).flat_map(|v| (0..width).map(move |u| (u, v)));
    for ((u, v), &sample) in row_by_row.zip(&samples) {
        assert_eq!(frame.sample(u, v), Some(sample), "({u}, {v})");
    }
    let beyond: u32 = tc.draw(gs::integers::<u32>().min_value(width));
    let below: u32 = tc.draw(gs::integers::<u32>().min_value(height));
    let anywhere: u32 = tc.draw(gs::integers());
    assert_eq!(frame.sample(beyond, anywhere), None);
    assert_eq!(frame.sample(anywhere, below), None);
}
