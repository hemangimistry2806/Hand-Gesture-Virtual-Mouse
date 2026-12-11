# SecureSight State Machine

Status: DRAFT v0.4 (reconstructed from agreed architecture and policy decisions)
Scope: Version 1 architecture and authorization-state behavior; this document does not authorize M1 implementation.

## 1. System boundary

SecureSight targets one Windows laptop. Python owns webcam capture, hand tracking, gesture recognition, and mouse execution. Node.js with Express owns WebAuthn authentication, sessions, policy, and authorization leases. SQLite stores application data. An HTML/CSS/JavaScript frontend communicates with the Node service. Python and Node communicate through secured local IPC.

Version 1 does not use face recognition, cloud services, or a multi-user architecture. `Mouse.py` remains unchanged as the original runnable baseline.

The backend is authoritative for session and lease issuance and revocation. Python verifies the lease and enforces local execution permission; Python must never promote itself to an authorized state.

## 2. States

Startup always enters `LOCKED`. Only `PRIVATE_ENGAGED` and `PUBLIC_ACTIVE` may execute mouse actions, and then only while authorization is valid and input is not suspended.

| State | Meaning | Mouse actions |
|---|---|---|
| `LOCKED` | No execution authorization is active. Startup, invalid authorization, emergency stop, lock gesture, explicit Node lock request, session deadline, camera failure, or unhandled fatal error leaves the controller here. | Prohibited |
| `PRIVATE_DISENGAGED` | An authenticated private session exists, but the user has not engaged control. | Prohibited |
| `PRIVATE_ENGAGED` | An authenticated session is valid and the configured hand is engaged with verified continuity. | Allowed only with valid lease and no input suspension |
| `PUBLIC_ACTIVE` | A guest public-mode session is valid. A guest session still requires a valid lease. | Allowed only with valid lease and no input suspension |

### 2.1 State transitions

- `LOCKED` to `PRIVATE_DISENGAGED`: Node has authenticated a user with a fresh passkey assertion, established a valid private session, and issued a valid lease. Python verifies the authorization; a gesture alone cannot cause this transition.
- `LOCKED` to `PUBLIC_ACTIVE`: Node has established a guest session and issued a valid lease; Python verifies it.
- `PRIVATE_DISENGAGED` to `PRIVATE_ENGAGED`: proposed open-palm engagement gesture is recognized for the configured hand for the proposed one-second hold, continuity is verified, and authorization remains valid. This gesture policy is an M2 decision, not an M1 feature.
- `PRIVATE_ENGAGED` to `PRIVATE_DISENGAGED`: the user disengages control through an M2 mechanism that remains to be decided. Expiry of the private hand-loss grace period instead transitions to `LOCKED`. The proposed fist lock gesture also transitions to `LOCKED`, not `PRIVATE_DISENGAGED`. The existing two-second fist in M1 remains an application-exit behavior, not either M2 transition.
- Any state to `LOCKED`: lease expiry or invalidity, emergency stop, lock gesture when applicable, Node lock request, session deadline expiry, camera failure, or unhandled fatal error.
- `PRIVATE_ENGAGED` or `PUBLIC_ACTIVE` to itself with input suspended: input permission is withdrawn while the session state remains. Recovery checks must pass before mouse actions resume.
- A mode change requires fresh passkey authentication. A public guest session does not become a private session by gesture or local Python decision.

The detailed user interface and exact transition protocol for session creation, engagement, mode changes, and recovery from `LOCKED` remain subject to the open decisions below. No gesture, client-side event, or backend outage grants permission by itself.

## 3. Authentication and leases

WebAuthn passkey authentication proves control of the authenticator; it does not prove that the person physically visible to the camera is the authenticator's owner. Private mode requires an authenticated session and engagement. Public mode uses a guest session but still requires a valid authorization lease. Mode changes require fresh passkey authentication.

Node owns session and lease issuance and revocation. Python validates each lease and is the final local enforcement point for mouse execution.

| Policy | Agreed value |
|---|---|
| Lease TTL | 15 seconds |
| Heartbeat interval | 5 seconds |
| Lease authentication | HMAC with a per-launch secret |
| Sequence numbers | Strictly increasing |
| Local expiration | Monotonic local deadlines |
| Backend unavailable | Existing valid lease may be used only until its original deadline; outage never extends it |
| Invalid lease | Immediately transition to `LOCKED` and discard the lease |
| Node restart | Revoke all sessions established before restart |
| Session renewal | Must not extend the original session deadline |
| Public session maximum | 30 minutes |
| Private session maximum | 8 hours |
| Fresh authentication window | 60 seconds |

A heartbeat or lease renewal cannot move the original session deadline. A late, repeated, malformed, or invalidly authenticated lease must not enable actions. Detailed wire format, clock-boundary handling, and key lifecycle remain open implementation decisions.

## 4. Hand tracking and continuity

M1 supports one hand. M2 requires two-hand tracking to distinguish the engaged hand from another hand. Each detected hand has its own landmark collection; landmarks from multiple hands must never be flattened or combined as one gesture input. Hand switching must be explicit and observable.

Private mode requires continuity of the engaged hand. If continuity is lost, input is suspended; recovery requires three consecutive valid frames from the configured engaged hand before input can resume. Public mode may resume with any detected hand after input suspension, but also requires three consecutive valid frames before mouse actions resume.

Treat these as distinct conditions:

- **Hand loss:** a fresh camera frame arrives but the required hand is absent.
- **Camera failure:** a frame cannot be acquired or the camera cannot be recovered.
- **Frame staleness:** the newest frame is older than the maximum permitted age, even if the camera has not yet reported a permanent failure.

## 5. Input suspension

Effective mouse permission requires all three conditions:

1. A valid, unexpired lease.
2. A state of `PRIVATE_ENGAGED` or `PUBLIC_ACTIVE`.
3. Input is not suspended.

Suspend input when no fresh frame is available for more than 250 ms, the required hand is missing, or private hand continuity is not verified. While suspended:

- Perform no mouse actions.
- Reset gesture state, landmarks, smoothing state, and gesture timers.
- Release any held mouse button.
- Do not resume silently; the applicable recovery checks must pass.
- Seed smoothing from the first newly mapped valid position after recovery.

Releasing a held button is cleanup, not a new user-requested click. If release itself fails, treat it as an execution failure and follow the fatal-error policy.

## 6. Recovery windows and timeouts

| Condition | Agreed timing/behavior |
|---|---|
| Maximum frame age | 250 ms; exceeding it suspends input |
| Private continuity recovery | Three consecutive valid frames from the configured engaged hand |
| Private hand-loss timer | 1.5 seconds from required-hand absence in otherwise fresh frames |
| Private frame-gap timer | 2 seconds from the start of a no-fresh-frame gap |
| `PRIVATE_DISENGAGED` grace-period timer | 8 seconds, owned by `PRIVATE_DISENGAGED` and independent of the hand-loss and frame-gap timers |
| Camera transient recovery window | 2 seconds |
| Camera failure timeout | 5 seconds |
| Public hand disappearance | Suspend input while no hand is detected; hand disappearance alone does not transition to `LOCKED`. Resume only after any detected hand is present for three consecutive valid frames |
| Public camera failure | Transition to `LOCKED` when camera failure is declared |

The camera transient recovery window is an early recovery attempt; the camera failure timeout is the maximum period before unrecovered failure is declared. The five-second timeout must not override a user-requested normal quit or prevent cleanup. Frame-age suspension applies throughout recovery. Exact retry cadence and how the 2-second transient window fits within the 5-second overall timeout are implementation details that must be documented during M2 design; they must not create a busy retry loop.

The private hand-loss timer applies only when fresh frames continue to arrive and the required hand is absent. The private frame-gap timer applies only while no fresh frame is available. They are separate timers for separate conditions: the 1.5-second hand-loss condition and 2-second frame-gap condition retain their own lock outcomes and are not accumulated into one timer. The 8-second grace-period timer belongs only to `PRIVATE_DISENGAGED`; it does not extend, reset, or override either shorter private lock condition. In public mode, hand loss alone does not lock; after input suspension, any detected hand must produce three consecutive valid frames before mouse actions resume. Authorization expiry and camera failure still lock.

### Case C — Two-hand tracking (M2)

M2 requires two-hand tracking to distinguish the configured engaged hand from
another visible hand. Keep each hand's landmarks in its own collection. Never
combine multiple hands into one gesture input. Continuity and hand switching
must follow section 4; switching is explicit and observable. M1 remains limited
to one tracked hand.

## 7. Lock conditions and emergency stop

Transition to `LOCKED` on:

- Lease expiry or invalid lease.
- Emergency stop.
- Lock gesture, once approved for M2.
- Node lock request.
- Session deadline expiry.
- Camera failure.
- Unhandled fatal error.

Backend unavailability is distinct from invalid authorization: retain an already valid lease only to its original monotonic deadline, then lock. Invalid authorization locks immediately and the lease is discarded.

Ctrl+Shift+F12 is a proposed emergency-stop hotkey pending verification, not a finalized or implemented feature. F12 may be reserved by Windows or another application. Its Windows global-hotkey implementation remains undecided. An emergency stop transitions to `LOCKED`; it does not automatically terminate the application. `q` is an application-exit key in the M1 baseline, not an emergency-stop transition.

## 8. M1 and M2 boundary

M1 preserves the original one-hand limit, `pyautogui.FAILSAFE = False`, the two-second fist application exit, and `q` application exit. M1 fixes B1, B2, B3, B4, B5, B7, and B9; B8 and B10 are measurement-only; B6, B11, B12, and B13 are deferred. In particular, M1 B4 camera recovery uses its baseline document's five-second recovery window and non-zero failure exit. M1 B5 execution failure surfaces the error, performs no further mouse actions in that run, guarantees cleanup, and exits non-zero. These M1 failures do not claim to implement the M2 `LOCKED` state.

M2 owns two-hand tracking, authorization state enforcement, the proposed one-second open-palm engagement and approximately 1.5-second fist lock gestures, Ctrl+Shift+F12 emergency stop, `pyautogui.FAILSAFE = True`, T9/lock-state behavior, and input suspension/recovery re-seeding. Do not move these M2 behaviors into M1.

M1 B7 retains baseline activation distance and left priority, with the intentional non-repeating edge behavior specified in `BASELINE_BEHAVIOR.md`. M2 must preserve that click policy unless a separately approved change says otherwise.

## 9. Shutdown and fatal errors

Graceful shutdown must first prohibit execution, release any held mouse button, release camera resources, close preview windows, and notify Node where possible. Cleanup must be attempted on every orderly exit and error path.

An unhandled fatal error transitions authorization to `LOCKED` and prohibits further mouse actions. If the process remains alive to report or coordinate that transition, it must remain locked; restart begins in `LOCKED` and requires fresh authorization. The precise M2 process policy after a fatal error, and how Node is notified when IPC is failing, require an explicit decision. A sudden process or system crash cannot guarantee release of held input, camera cleanup, window closure, or notification to Node; this limitation cannot be eliminated by a graceful-shutdown contract.

M1 has a stricter run-level response to a mouse execution error: terminate that application run with non-zero status after guaranteed cleanup, as specified in `BASELINE_BEHAVIOR.md` B5. This is not a T9 implementation.

## 10. Open Decisions

1. Gesture geometry, hand selection criteria, and validation fixture coverage for engagement and lock gestures.
2. Exact user-visible authorization and recovery flows, including fresh passkey authentication after emergency stop or lock.
3. Windows implementation for the proposed Ctrl+Shift+F12 global hotkey and how to detect conflicts/reservation.
4. Exact secured local IPC transport, message schema, key provisioning, and per-launch HMAC secret handling.
5. Lease wire format, replay handling beyond increasing sequence numbers, and boundary behavior near monotonic deadlines.
6. Exact M2 disengagement mechanism and user feedback for the 8-second disengaged grace period and private hand-loss/frame-gap thresholds.
7. How the 2-second camera transient recovery window operates inside the 5-second camera failure timeout, including retry cadence.
8. M2 fatal-error process lifetime and coordination with Node when IPC itself fails.
9. Whether mirroring and handedness labels are used for continuity or only diagnostics.

