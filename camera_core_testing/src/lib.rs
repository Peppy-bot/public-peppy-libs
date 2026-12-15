//! The assertions the harness tests of the simulated camera relays,
//! sim_rgb_camera and sim_rgbd_camera, share. Each takes the relay's
//! generated members by their modules, and the harness, the mock of the
//! response model, the timeout, the camera and the expected message from the
//! test, so a test reads what it checks at its call.
//!
//! - [`assert_refuses!`]: each exposed control of a relay whose control slot
//!   is vacant gives an error reply with `rejected` and the message of the
//!   vacant slot.
//! - [`assert_forwards!`]: each exposed control of a relay goes to its twin on
//!   the response model with the request's own fields under the camera's
//!   name with no robot, and the model's answer comes back verbatim.
//!
//! Each expands inside an async test that returns a `Result`, with the
//! modules of the members it names in scope.

/// Asserts that each exposed control `$service` of a relay without a
/// response model, polled on `$harness` with `$request` within `$timeout`,
/// gives an error reply with `rejected` and `$message`.
#[macro_export]
macro_rules! assert_refuses {
    (
        harness: $harness:expr,
        timeout: $timeout:expr,
        message: $message:expr,
        $($service:ident => $request:expr),+ $(,)?
    ) => {
        $({
            let error = $service::poll(&$harness, &$request, $timeout)
                .await
                .expect_err(concat!(
                    stringify!($service),
                    " must give an error reply without a response model"
                ));
            assert_eq!(
                $service::Failure::of(&error),
                Some($service::Failure::new(
                    $service::FailureKind::Rejected,
                    $message
                ))
            );
        });+
    };
}

/// Asserts that each exposed control `$service`, polled on `$harness` with
/// `$request` within `$timeout`, goes to its twin `$twin` on the mock of the
/// response model `$model` once, naming `$camera` and no robot, and that the
/// relay answers the `$reading` of the model's scripted `$answer`. `$expect`
/// checks the rest of the captured request.
#[macro_export]
macro_rules! assert_forwards {
    (
        harness: $harness:expr,
        model: $model:expr,
        camera: $camera:expr,
        timeout: $timeout:expr,
        $($service:ident => $twin:ident {
            request: $request:expr,
            answer: $answer:expr,
            reading: $reading:ident,
            expect: $expect:expr $(,)?
        }),+ $(,)?
    ) => {
        $({
            $model.$twin.enqueue_response($answer)?;
            let response = $service::poll(&$harness, &$request, $timeout).await?;
            assert_eq!(response.$reading, $answer.$reading);
            let captured = $model.$twin.captured()?;
            assert_eq!(captured.len(), 1, stringify!($twin));
            assert_eq!(captured[0].camera, $camera);
            // The relay names no robot: the simulation tells its robot by
            // the pair the relay holds.
            assert_eq!(captured[0].robot, None);
            $expect(&captured[0]);
        });+
    };
}
