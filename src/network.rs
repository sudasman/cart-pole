//the agent will balance a pole ontop of a cart
//the agent will choose to either, move the cart left or right for the sake of balancing
//Observation: 4 floats (cart position, cart velocity, pole angle, pole angular velocity)
//made up of two networks, the online network and the target network

// --- acting phase (every step) ---
// 1. the online network takes the 4 state variables and outputs 2 Q-values (q_left, q_right)
// 2. run epsilon-greedy on those Q-values to pick the action
// 3. the environment physics computes next_state, reward, terminated from state + action
// 4. push (state, action, reward, next_state, terminated) into the experience buffer
//    then state = next_state (or env.reset() if terminated)

// --- learning phase (every step once the buffer is warm) ---
// 5. sample a random batch of transitions from the buffer
// 6. online network on the batch's states -> Q-values, keep only the Q-value of the action taken (q_pred)
// 7. target network on the batch's next_states -> Q-values, take the max (max_next_q)
// 8. td_target = reward + gamma * max_next_q * (1 - terminated)    (Bellman)
// 9. loss = huber(q_pred, td_target)
// 10. backpropagate through the online network only, optimizer updates its weights
//     (td_target is treated as a constant, no gradient through the target network)

// --- housekeeping ---
// 11. every N steps, copy the online weights into the target network
// 12. decay epsilon

trait Network {
    fn forward();

    fn backward();
}

struct DeepQNetwork<const PREV_NEURONS: usize, const NEURONS: usize> {
    online_network: OnlineNetwork<PREV_NEURONS, NEURONS>,
    target_network: TargetNetwork<PREV_NEURONS, NEURONS>,
    replay_buffer: ReplyBuffer,
}

enum ActivationFunction {
    Sigmoid,
}

struct OnlineNetwork<const PREV_NEURONS: usize, const NEURONS: usize>(
    Vec<Layer<PREV_NEURONS, NEURONS>>,
);

struct TargetNetwork<const PREV_NEURONS: usize, const NEURONS: usize>(
    Vec<Layer<PREV_NEURONS, NEURONS>>,
);

impl<const PREV_NEURONS: usize, const NEURONS: usize> Network
    for OnlineNetwork<PREV_NEURONS, NEURONS>
{
    fn forward() {}
    fn backward() {}
}

impl<const PREV_NEURONS: usize, const NEURONS: usize> Network
    for TargetNetwork<PREV_NEURONS, NEURONS>
{
    fn forward() {}
    fn backward() {}
}

struct Layer<const PREV_NEURONS: usize, const NEURONS: usize> {
    weight: [[f64; PREV_NEURONS]; NEURONS],
    bias: [f64; NEURONS],
}

struct ReplyBuffer(Vec<Transition>);

struct Transition {
    state: StateValue,
    //either left or right
    action: u8,
    reward: u8,
    next_state: StateValue,
    terminated: bool,
}

struct StateValue {
    cart_position: f32,
    cart_velocity: f32,
    pole_angle: f32,
    pole_angular_velocity: f32,
}

pub fn new() {}
