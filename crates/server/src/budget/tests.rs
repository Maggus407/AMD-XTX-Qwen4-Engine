use super::*;

const END: u32 = 9;

fn budget(n: usize) -> Budget {
    Budget {
        n,
        end_id: END,
        forced: vec![1, END, 2],
    }
}

#[test]
fn zero_cuts_before_the_first_token() {
    let mut t = Track::new(budget(0));
    assert_eq!(t.push(&[5, 6]), Step::Spent { keep: 0 });
    assert_eq!(t.n, 0);
    // done: a later slice is not counted again
    assert_eq!(t.push(&[7]), Step::Think { keep: 1 });
    assert_eq!(t.n, 0);
}

#[test]
fn zero_with_end_first() {
    let mut t = Track::new(budget(0));
    assert_eq!(t.push(&[END, 5]), Step::Spent { keep: 0 });
    assert!(t.done);
}

#[test]
fn reached_mid_round() {
    // budget 5, slices of 4: the second one goes past it
    let mut t = Track::new(budget(5));
    assert_eq!(t.push(&[1, 2, 3, 4]), Step::Think { keep: 4 });
    assert_eq!(t.push(&[5, 6, 7, 8]), Step::Spent { keep: 1 });
    assert_eq!(t.n, 5);
    assert!(t.done);
}

#[test]
fn end_inside_the_budget() {
    // budget 5, the slice holds `</think>` at 3: the model closed it inside the budget
    let mut t = Track::new(budget(5));
    assert_eq!(t.push(&[1, 2, 3, END, 4]), Step::Closed { at: 3 });
    assert_eq!(t.n, 4);
}

#[test]
fn reached_exactly() {
    let mut t = Track::new(budget(4));
    assert_eq!(t.push(&[1, 2, 3, 4]), Step::Spent { keep: 4 });
    assert_eq!(t.n, 4);
}

#[test]
fn closed_before_the_budget() {
    let mut t = Track::new(budget(10));
    assert_eq!(t.push(&[1, 2]), Step::Think { keep: 2 });
    assert_eq!(t.push(&[3, END]), Step::Closed { at: 1 });
    assert_eq!(t.n, 4);
    assert!(t.done);
}

#[test]
fn end_after_the_budget_position() {
    let mut t = Track::new(budget(3));
    assert_eq!(t.push(&[1, 2, 3, END]), Step::Spent { keep: 3 });
    assert_eq!(t.n, 3);
    // the forced tokens end the block; nothing more is counted
    assert_eq!(t.push(&[4, 5]), Step::Think { keep: 2 });
    assert_eq!(t.n, 3);
}

#[test]
fn end_after_the_budget_in_a_later_slice() {
    let mut t = Track::new(budget(3));
    assert_eq!(t.push(&[1, 2]), Step::Think { keep: 2 });
    assert_eq!(t.push(&[3, 4, END]), Step::Spent { keep: 1 });
    assert_eq!(t.n, 3);
}

#[test]
fn tokens_after_the_end_in_the_same_slice_are_kept() {
    let b = budget(100);
    let end = b.end_id;
    let mut t = Track::new(b);
    assert_eq!(t.step(&[end + 1, end, end + 2, end + 3]), (4, false));
    assert_eq!(t.step(&[end + 4]), (1, false));
}

#[test]
fn usage_matches_the_output_across_a_forced_close() {
    #[derive(Default)]
    struct Capture(Vec<u32>);
    impl Sink for Capture {
        fn tokens(&mut self, toks: &[u32]) -> bool {
            self.0.extend(toks);
            true
        }
        fn finish(
            self: Box<Self>,
            _: std::result::Result<crate::worker::GenStats, crate::worker::Failure>,
        ) {
        }
    }
    let mut sink = Capture::default();
    let g = run(
        &[8],
        &budget(1),
        6,
        &AtomicBool::new(false),
        &mut sink,
        |prompt, n, emit| {
            let tokens = if prompt.len() == 1 {
                vec![3, 4, 5]
            } else {
                assert_eq!(prompt, [8, 3, 1, END, 2]);
                assert_eq!(n, 2);
                vec![6, 7]
            };
            let cancelled = !emit(&tokens);
            Ok(spec::Generated {
                tokens,
                cancelled,
                stats: Default::default(),
                drafts: vec![],
                eog: false,
                first_logits: None,
            })
        },
    )
    .unwrap();
    assert_eq!(sink.0, [3, 1, END, 2, 6, 7]);
    assert_eq!(g.tokens, sink.0);
}
