//! What the tests of the camera nodes share.
//!
//! - [`FakeDevice`]: a camera's device played in memory, for a node that
//!   writes a control and answers what the device holds.
//! - [`assert_refuses!`]: each exposed control gives an error reply with
//!   `rejected` and one message, such as a relay whose control slot is vacant
//!   or a camera asked for a setpoint its mode does not take.
//! - [`assert_forwards!`]: each exposed control of a relay goes to its twin on
//!   the response model with the request's own fields under the camera's
//!   name with no robot, and the model's answer comes back verbatim.
//!
//! Each assertion takes the node's generated members by their modules, and
//! the harness, the mock of the response model, the timeout, the camera and
//! the expected message from the test, so a test reads what it checks at its
//! call. Each expands inside an async test that returns a `Result`, with the
//! modules of the members it names in scope.

mod device;

pub use device::FakeDevice;

/// Asserts that each exposed control `$service`, polled on `$harness` with
/// `$request` within `$timeout`, gives an error reply with `rejected` and
/// `$message`.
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
                .expect_err(concat!(stringify!($service), " must give an error reply"));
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
/// checks the rest of the captured request. An answer that differs from the
/// request's value tells a relayed answer from an echoed request.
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
            let answer = $answer;
            let expected = answer.$reading.clone();
            $model.$twin.enqueue_response(answer)?;
            let response = $service::poll(&$harness, &$request, $timeout).await?;
            assert_eq!(
                response.$reading,
                expected,
                concat!(stringify!($service), " relays the model's answer")
            );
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
