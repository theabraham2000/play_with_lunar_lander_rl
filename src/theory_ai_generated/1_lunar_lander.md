# **Reinforcement Learning: From Fundamentals to LunarLander**

We'll approach this as a practical machine learning project rather than just studying theory.

Our objective is to understand reinforcement learning (RL), implement an agent that learns to land a spacecraft using **Farama Foundation's Gymnasium LunarLander**, and compare two approaches:

1. **Traditional Reinforcement Learning:** Q-Learning and discretized state spaces.
2. **Neural Network-based Reinforcement Learning:** Deep Q-Network (DQN).

By the end, you should understand not just how to make an agent work, but why each algorithm works, where it fails, and when to use it.

# **1. Introduction to Reinforcement Learning**

## **1.1 What is Reinforcement Learning?**

Imagine you have a spacecraft and want it to land safely on a landing platform.

You don't explicitly program every possible situation:

- If the spacecraft moves left, apply right thrust.
- If it moves too quickly, reduce its velocity.
- If it is approaching the platform, stabilize it.
- If it touches the platform safely, stop.

Instead, you let an agent interact with a simulated environment and learn which actions produce better outcomes.

This is Reinforcement Learning.

[Reinforcement learning for AI engineers: How RL works, core trade-offs, and when not to use it | by Dave Davies | May, 2026 | Medium](https://images.openai.com/static-rsc-4/C5fftL_LGW66znpaMX39noe_UBbc7r2ctyetssw3c1ZLgA9OWpDVpC0LLmBy5v-e_R8wLNQvmh73wMQtMW_YdPTF0xxLJ5FWzonODyH4i7Upi_MenKphkSBTzfYc0DHy65DyoI3DPTM8SPaaUR98zIKJde71LzFvSmFbOiVnpaA?purpose=inline)

[medium.com](https://medium.com/%40online-inference/reinforcement-learning-for-ai-engineers-how-rl-works-core-trade-offs-and-when-not-to-use-it-b85cc601283f?utm_source=chatgpt.com)

The central idea:

**An agent learns by interacting with an environment and receiving rewards or penalties.**

There are five fundamental components:

| Component   | Meaning                    | LunarLander example                    |
| ----------- | -------------------------- | -------------------------------------- |
| Agent       | Decision-maker             | Landing controller                     |
| Environment | World in which it operates | LunarLander simulation                 |
| State       | Current situation          | Position, velocity, angle              |
| Action      | Decision made by agent     | Fire left/right/main engine            |
| Reward      | Feedback                   | Positive reward for successful landing |

## **1.2 The RL interaction loop**

The agent and environment interact repeatedly:

**1. Observe state**

Where is the spacecraft? How fast is it moving?

**2. Choose action**

Which engine should be activated?

**3. Environment responds**

The spacecraft moves and its state changes.

**4. Receive reward**

Was that action beneficial?

Repeat until the episode terminates

This process is repeated thousands of times during training.

## **1.3 The mathematical foundation: Markov Decision Process**

Most standard RL problems can be modeled as a Markov Decision Process (MDP).

An MDP is represented by:

\\[ \mathcal{M}=(S,A,P,R,\gamma) \\]

Where:

| Symbol           | Meaning                            |
| ---------------- | ---------------------------------- |
| \\(S\\)          | Set of possible states             |
| \\(A\\)          | Set of possible actions            |
| \\(P(s'\|s,a)\\) | Probability of reaching next state |
| \\(R(s,a,s')\\)  | Reward received                    |
| \\(\gamma\\)     | Discount factor                    |

The Markov property means that the current state contains all the information needed to predict the next state distribution, given an action.

### **What does the agent actually optimize?**

The agent wants to maximize cumulative discounted reward:

\\[ G_t = \sum\_{k=0}^{\infty}\gamma^k r\_{t+k+1} \\]

Here:

- Immediate rewards matter.
- Future rewards matter too.
- \\(\gamma\\) controls how much the agent values future rewards.

For example, an agent should not burn all its fuel just to receive an immediate benefit if doing so makes landing impossible.

## **1.4 Important RL terminology**

| Concept                    | Explanation                                     |
| -------------------------- | ----------------------------------------------- |
| Episode                    | One complete landing attempt                    |
| Policy \\(\pi\\)           | Strategy for selecting actions                  |
| Return                     | Sum of rewards over an episode                  |
| Value function \\(V(s)\\)  | Expected future return from a state             |
| Q-function \\(Q(s,a)\\)    | Expected future return from a state-action pair |
| Exploration                | Trying different actions                        |
| Exploitation               | Choosing actions already believed to be good    |
| Learning rate \\(\alpha\\) | How quickly estimates are updated               |

The exploration-exploitation trade-off is particularly important.

An agent that always chooses what it currently believes is best might never discover a better strategy.

# **2. Understanding Gymnasium LunarLander**

[Luna Lander RL | Donelon Graham Berger](https://images.openai.com/static-rsc-4/x23MxAMxFqWME6X_qc7a3JOskjLZyLEFjhJ6dGPdLpNWiUhcpF3dK75NyUeobNlLuJnI0PqLqyoCkVk0x1FGGesHqDiHWb663OsBPUupdUnDQsyNq3AUb2YUJVYQBuU4tX3AXsCTb_7oDE6XrbwRe5DnpWGsJA7oSWaHDJtXE5I?purpose=inline)

Our environment is:

`LunarLander-v3`

Documentation: [Gymnasium LunarLander documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/?utm_source=chatgpt.com).

The task is to land a spacecraft safely between two landing flags.

## **2.1 State space**

The environment provides an observation containing eight continuous values.

\\[ s = [x,y,v_x,v_y,\theta,\omega,c_1,c_2] \\]

| Index | Variable     | Meaning                    |
| ----- | ------------ | -------------------------- |
| 0     | \\(x\\)      | Horizontal position        |
| 1     | \\(y\\)      | Vertical position          |
| 2     | \\(v_x\\)    | Horizontal velocity        |
| 3     | \\(v_y\\)    | Vertical velocity          |
| 4     | \\(\theta\\) | Spacecraft angle           |
| 5     | \\(\omega\\) | Angular velocity           |
| 6     | \\(c_1\\)    | First landing leg contact  |
| 7     | \\(c_2\\)    | Second landing leg contact |

The first six variables are continuous. The last two indicate landing-leg contact.

This is important because it determines which RL algorithms are practical.

## **2.2 Action space**

LunarLander has four discrete actions:

| Action                        | Value | Behavior                        |
| ----------------------------- | ----- | ------------------------------- |
| Do nothing                    | 0     | No engine                       |
| Fire left orientation engine  | 1     | Rotate spacecraft one way       |
| Fire main engine              | 2     | Apply upward thrust             |
| Fire right orientation engine | 3     | Rotate spacecraft the other way |

These actions make LunarLander suitable for discrete-action RL algorithms such as Q-Learning and DQN.

## **2.3 Reward system**

The environment rewards desirable landing behavior and penalizes undesirable outcomes.

Broadly:

- Moving toward the landing pad is rewarded.
- Reducing velocity is beneficial.
- Reducing excessive rotation is beneficial.
- Leg contact contributes positively.
- A successful landing provides a substantial reward.
- Crashing incurs a substantial penalty.
- Engine usage incurs fuel-related costs.

An important lesson: **RL doesn't need to know what a good landing looks like. It needs a reward function that makes good landings desirable.**

One correction worth noting: the environment has infinite fuel, so fuel management is not actually a constraint in the standard LunarLander implementation. However, engine usage is penalized through rewards. Also, a score of 200 or more is considered a solved episode by the environment's documentation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://gymnasium.farama.org\&sz=32)

Gymnasium Documentation+1



# **3. Set up the environment**

We'll use Python, Gymnasium, NumPy, PyTorch, and Matplotlib.

## **3.1 Installation**

Create a virtual environment if possible, then install:

```
pip install "gymnasium[box2d]"
pip install numpy matplotlib pandas
pip install torch
```

## **3.2 Initialize LunarLander**

Create `01_environment.py`.

```
import gymnasium as gymenv = gym.make(    "LunarLander-v3",    render_mode="human")observation, info = env.reset(seed=42)print("Observation:", observation)print("Observation shape:", env.observation_space.shape)print("Action space:", env.action_space)for episode in range(3):    observation, info = env.reset()    total_reward = 0    terminated = False    truncated = False    while not (terminated or truncated):        action = env.action_space.sample()        observation, reward, terminated, truncated, info = (            env.step(action)        )        total_reward += reward    print("Episode reward:", total_reward)env.close()
```

Run:

```
python 01_environment.py
```

You should see the spacecraft attempting to land with completely random actions.

It will generally perform poorly.

That's intentional. We need a baseline before introducing learning.

## **3.3 Understand the Gymnasium API**

There are two functions you must understand:

**Reset**

```
observation, info = env.reset()
```

Starts a new episode.

**Step**

```
observation, reward, terminated, truncated, info = env.step(action)
```

Returns:

- `observation`: New state.
- `reward`: Immediate reward.
- `terminated`: Whether the task reached a terminal condition.
- `truncated`: Whether an external time limit ended the episode.
- `info`: Additional information.

Always finish an episode when either `terminated` or `truncated` is true. This distinction becomes particularly important when implementing learning algorithms.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



# **4. Approach One: Traditional Reinforcement Learning**

Let's start without neural networks.

We'll implement **Tabular Q-Learning**.

This is important because it exposes the actual mechanics of reinforcement learning without hiding them behind a neural network.

## **4.1 What is Q-Learning?**

Q-Learning attempts to learn the value of taking an action in a particular state.

We maintain a Q-table:

\\[ Q(s,a) \\]

For every state-action pair, we store an estimate of the expected future reward.

Suppose the agent observes a particular situation:

- It is moving downwards.
- It is slightly left of the landing pad.
- Its spacecraft is tilted.

The Q-table might conceptually contain:

| Action       | Q-value |
| ------------ | ------- |
| Do nothing   | 12      |
| Left engine  | 8       |
| Main engine  | 25      |
| Right engine | 10      |

The agent chooses the action with the highest Q-value.

In this example, it chooses the main engine.

But how does the agent learn these values?

## **4.2 Bellman equation**

This is the central equation behind Q-Learning:

\\[ Q(s,a) \leftarrow Q(s,a)+ \alpha\left[ r+\gamma\max\_{a'}Q(s',a')-Q(s,a) \right] \\]

Let's understand every term.

| Term                | Meaning                      |
| ------------------- | ---------------------------- |
| \\(Q(s,a)\\)        | Current estimate             |
| \\(\alpha\\)        | Learning rate                |
| \\(r\\)             | Immediate reward             |
| \\(\gamma\\)        | Discount factor              |
| \\(\max Q(s',a')\\) | Best estimated future action |
| \\(s'\\)            | Next state                   |

The expression inside the brackets is called the TD error:

\\[ \delta = r+\gamma\max\_{a'}Q(s',a')-Q(s,a) \\]

The agent updates its estimate based on the difference between what it expected and what actually happened.

**Intuition:** If an action leads to a better future than expected, increase its Q-value. If it leads to a worse future, decrease its Q-value.

## **4.3 The problem: LunarLander has continuous states**

Our observation contains eight values.

Imagine discretizing each variable into just 10 intervals.

The total number of possible discretized states would be:

\\[ 10^8=100,000,000 \\]

With four actions:

\\[ 100,000,000 \times 4 =400,000,000 \\]

That's an enormous Q-table.

Most states would never even be visited during training.

This is called the curse of dimensionality.

## **4.4 Solution: State discretization**

Instead of using every possible floating-point value, divide continuous variables into intervals.

For example:

| Horizontal velocity | Discretized state  |
| ------------------- | ------------------ |
| Less than -0.5      | Strongly left      |
| -0.5 to -0.1        | Slightly left      |
| -0.1 to 0.1         | Approximately zero |
| 0.1 to 0.5          | Slightly right     |
| Greater than 0.5    | Strongly right     |

We do something similar for other continuous variables.

This transforms continuous observations into discrete state representations.

Let's implement it.

## **4.5 Implement discretization**

Create `02_q_learning.py`.

```
import gymnasium as gymimport numpy as npfrom collections import defaultdictenv = gym.make("LunarLander-v3")# Discretization boundariesbins = [    np.linspace(-1.5, 1.5, 8),   # x    np.linspace(-0.5, 1.5, 8),   # y    np.linspace(-2, 2, 8),       # vx    np.linspace(-2, 2, 8),       # vy    np.linspace(-1, 1, 8),       # angle    np.linspace(-2, 2, 8),       # angular velocity]def discretize(observation):    discrete_state = []    for i in range(6):        value = observation[i]        index = np.digitize(value, bins[i])        discrete_state.append(index)    # Preserve landing leg contact information    discrete_state.append(int(observation[6]))    discrete_state.append(int(observation[7]))    return tuple(discrete_state)# Q-tableQ = defaultdict(lambda: np.zeros(4))
```

### **Understand what you just implemented**

There are four major operations:

1. Observe the current state.
2. Select an action using epsilon-greedy.
3. Observe the reward and next state.
4. Update the Q-table using the Bellman equation.

### **Exploration vs exploitation**

Our policy is:

\\[ a = \begin{cases} \text{Random action} & \text{with probability }\epsilon\\\ \arg\max_a Q(s,a) & \text{otherwise} \end{cases} \\]

Initially:

\\[ \epsilon=1.0 \\]

The agent explores completely randomly.

As training progresses, epsilon decreases.

Eventually:

\\[ \epsilon=0.05 \\]

The agent mostly exploits its learned knowledge while retaining some exploration.

### **An important limitation**

This implementation is a learning exercise, not a guaranteed LunarLander solver.

Discretization loses information. For example, two spacecraft states with different velocities may be mapped to the same discrete state.

Also, our bins cover selected ranges, not every possible observation value.

This is precisely where neural networks become interesting.

# **5. Approach Two: Neural Network-based Reinforcement Learning**

Now let's solve the state representation problem differently.

Instead of maintaining a Q-table, we approximate the Q-function using a neural network.

This is called **Deep Q-Learning**, or DQN.

## **5.1 From Q-table to neural network**

Traditional Q-Learning:

\\[ (s,a)\rightarrow Q(s,a) \\]

Deep Q-Learning:

\\[ s \rightarrow NeuralNetwork \rightarrow [Q(s,a_1),Q(s,a_2),Q(s,a_3),Q(s,a_4)] \\]

The neural network receives the eight-dimensional observation and predicts four Q-values.

[Deep Q Learning: A Deep Reinforcement Learning Algorithm | by Renu Khandelwal | Medium](https://images.openai.com/static-rsc-4/YlENiPpFNi94goxs50KXCKaYZ-yy2UPc3quvuTvFiyq6Yj66-W500eiQCPf45fPxETNQmjdZI6fVsoyl07nL_YUOPuvlegTOrv6kLJzTVSg5d0kE5RhM7sPTufiKjhKnLazE4Dzu3Wrpb-xyaKis61tFkWWbuAdrxFF1mI5_ExQ?purpose=inline)

[arshren.medium.com](https://arshren.medium.com/deep-q-learning-a-deep-reinforcement-learning-algorithm-f1366cf1b53d?utm_source=chatgpt.com)

For example:

Input:

```
[    0.2,    0.8,    -0.1,    -0.4,    0.05,    0.02,    0.0,    0.0]
```

Output:

```
[    12.4,    8.2,    25.7,    10.3]
```

The agent selects action 2 because it has the highest estimated Q-value.

Notice that the neural network does not directly learn to output an action. It learns action values, and the policy selects the best action.

## **5.2 Neural network architecture**

For LunarLander, a simple fully connected network is sufficient to get started.

## **DQN architecture**

**8**

Inputs

**128**

Hidden 1

**128**

Hidden 2

**4**

Q-values

Fully connected layers with ReLU activations between hidden layers.

We use:

- Input layer: 8 neurons.
- Hidden layer 1: 128 neurons.
- Hidden layer 2: 128 neurons.
- Output layer: 4 neurons.

The architecture is a starting point, not a uniquely optimal design.

## **5.3 Why ordinary neural networks are not enough**

There is a problem.

If we simply train a neural network using consecutive experiences, learning can become unstable.

Two major techniques help solve this:

**1. Experience Replay**

Store past experiences:

\\[ (s,a,r,s',done) \\]

in a replay buffer.

Instead of learning from only the latest experience, randomly sample batches of past experiences.

This reduces the correlation between consecutive training samples.

**2. Target Network**

Maintain two networks:

- Online network: Updated through gradient descent.
- Target network: Provides more stable target Q-values.

Periodically copy the online network's weights into the target network.

These two techniques are fundamental parts of the original DQN approach.

## **5.4 DQN training algorithm**

The target value is:

\\[ y = r + \gamma(1-d)\max\_{a'}Q\_{\text{target}}(s',a') \\]

Where \\(d=1\\) when the environment genuinely terminates.

We train the online network to minimize:

\\[ L(\theta)= \mathbb{E}\left[ (y-Q\_{\theta}(s,a))^2 \right] \\]

In practice, we'll use the Huber loss (`SmoothL1Loss`), which is less sensitive to large errors than ordinary squared error.

The training process looks like this:

**Environment observation**

8-dimensional state

**Online Q-network**

Predict four action values

**Epsilon-greedy action selection**

**Store experience in replay buffer**

**Sample random mini-batch**

**Online network**

Current Q-values

**Target network**

Target Q-values

**Calculate loss and update online network**

## **5.5 Implement DQN using PyTorch**

Create `03_dqn.py`.

This is a complete starting implementation.

```
import gymnasium as gymimport numpy as npimport randomfrom collections import dequeimport torchimport torch.nn as nnimport torch.optim as optim# -------------------------------# Configuration# -------------------------------EPISODES = 1500GAMMA = 0.99LR = 0.0005BATCH_SIZE = 64BUFFER_SIZE = 100000EPSILON = 1.0EPSILON_MIN = 0.05EPSILON_DECAY = 0.995TARGET_UPDATE = 1000device = torch.device(    "cuda" if torch.cuda.is_available() else "cpu")# -------------------------------# Environment# -------------------------------
```

A few implementation details matter:

- `gather()` extracts the Q-value corresponding to the action actually taken.
- `torch.no_grad()` prevents gradient tracking when calculating targets.
- `optimizer.step()` updates the online network.
- The target network is synchronized periodically.
- We store `terminated`, rather than `terminated or truncated`, in the replay buffer. This allows bootstrapping at an external time-limit truncation.

## **5.6 Evaluate the trained agent**

Training performance and evaluation performance are different.

During training, the agent explores.

During evaluation, we want to see what it learned without random actions.

Create `04_evaluate.py`.

```
import gymnasium as gymimport torchimport torch.nn as nnimport numpy as npenv = gym.make(    "LunarLander-v3",    render_mode="human")state_size = 8action_size = 4class DQN(nn.Module):    def __init__(self):        super().__init__()        self.network = nn.Sequential(            nn.Linear(state_size, 128),            nn.ReLU(),            nn.Linear(128, 128),            nn.ReLU(),            nn.Linear(128, action_size)        )    def forward(self, x):        return self.network(x)device = torch.device(    "cuda" if torch.cuda.is_available() else "cpu")model = DQN().to(device)
```

This lets us assess how consistently the learned policy performs across different initial conditions.

# **6. Traditional RL vs Deep RL**

Now let's compare both approaches.

| Property           | Tabular Q-Learning          | DQN                          |
| ------------------ | --------------------------- | ---------------------------- |
| Representation     | Q-table                     | Neural network               |
| State space        | Discretized                 | Continuous input             |
| Memory             | Depends on table size       | Network + replay buffer      |
| Generalization     | Limited                     | Can generalize               |
| Implementation     | Simpler                     | More complex                 |
| Training stability | Sensitive to discretization | Sensitive to hyperparameters |
| Large state spaces | Poor scalability            | Better scalability           |
| Explainability     | Easier to inspect           | Harder to inspect            |

There is an important distinction:

**DQN is not an entirely different RL objective. It is Q-Learning with a neural network approximating the Q-function.**

The underlying Bellman learning principle is still there.

## **6.1 What I expect you to observe**

**Expected learning behavior**

Conceptual illustration, not measured training results.

Illustrative reward trajectories only; actual training curves depend on hyperparameters and random seeds.

Tabular Q-LearningDQN

-300-15001503000100200300400500600700800900

Don't expect the actual results to follow this illustration. Either method can perform poorly with unsuitable hyperparameters, and the particular tabular implementation may struggle substantially.

The more important experiment is to compare:

1. Average reward over the last 100 episodes.
2. Number of successful landings.
3. Crash frequency.
4. Training time.
5. Variance across evaluation episodes.

# **7. How to measure whether your agent is learning**

Do not judge an RL model by watching one successful landing.

RL is stochastic. An agent might land successfully once and crash in its next five attempts.

Use quantitative evaluation.

## **7.1 Metrics to track**

| Metric                  | What it tells you                      |
| ----------------------- | -------------------------------------- |
| Episode reward          | Overall performance                    |
| 100-episode mean reward | Learning progress                      |
| Success rate            | How often the agent lands successfully |
| Crash rate              | How often the agent fails              |
| Episode length          | How long landing attempts take         |
| Training loss           | How well the network fits its targets  |

For LunarLander, a score of 200 or higher is the documented solved-episode threshold.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://gymnasium.farama.org\&sz=32)

Gymnasium Documentation+1



## **7.2 Plot training rewards**

Add this to the end of your training scripts:

```
import matplotlib.pyplot as pltimport numpy as nprewards = np.array(episode_rewards)window = 100moving_average = np.convolve(    rewards,    np.ones(window) / window,    mode="valid")plt.figure(figsize=(12, 5))plt.plot(rewards, alpha=0.25, label="Episode reward")plt.plot(    np.arange(window - 1, len(rewards)),    moving_average,    label="100-episode average")plt.axhline(    200,    linestyle="--",    label="Solved threshold")plt.xlabel("Episodes")plt.ylabel("Reward")plt.title("LunarLander Training Performance")plt.legend()plt.grid()
```

The moving average is particularly useful because individual episode rewards can fluctuate considerably.

# **8. Recommended project structure**

Keep your implementations separate so that you can compare them fairly.

```
lunarlander-rl/
│
├── 01_environment.py
│
├── 02_q_learning.py
│
├── 03_dqn.py
│
├── 04_evaluate.py
│
├── agents/
│   ├── q_learning.py
│   └── dqn.py
│
├── models/
│   └── lunarlander_dqn.pth
│
├── results/
│   ├── q_learning_rewards.csv
│   ├── dqn_rewards.csv
│   └── comparison.png
│
└── README.md
```

# **9. What should you learn after DQN?**

Once you understand DQN, there are several interesting directions.

[Using Double DQN to Land a Spaceship | kennethlimjf](https://images.openai.com/static-rsc-4/u2adqsHgqa17XfIWu0xhjzGWpNXD2ca73LJi4469fkN9aGH4Etf8AWQndZocEXMHk3BNVnk2VomrU7k51uvZGsSIuyCpxezmInWYVhFjljHKkSXXj1HVgw4x62E07gMYvo_TfY4K9djCAG8FTYVpydTsexP_3owItRgrRQHb6GQ?purpose=inline)

**1. Double DQN**

Reduces overestimation of action values by separating action selection from action evaluation.

[Deep Q-Network (DQN) Explained | AI Tutorial | Next Electronics](https://images.openai.com/static-rsc-4/1X5hXeAw1ICD6knzleoqZOvSn5Wet6PftyWtyqLQWsgyxir5CZFXAase20WN6bHn2hnX-s4WrIZmjfBAUUsomeoeWnGqz4ioZqQ1xZMBxv4z6ekLOg0nLRdI1hcmwzhirt_Wf7UQ48jdC0NKvU-gCOU4Zpw-BM7QHAYhK0CSc-4?purpose=inline)

**2. Dueling DQN**

Separates state-value estimation from action advantage estimation.

[Prioritized Experience Replay in DQN | AI Tutorial | Next Electronics](https://images.openai.com/static-rsc-4/HIsM4Bb3mWoAKSEHfNBNcwd6U1xXrTo_CpJK4KXgkkD_A0qvUPW2nWNdeyhlijPEhRYLgODEv7ua3P_xh98J6QDm2vxRsK6jSVou9UPkAEHI_U7Y2iO8JyI6GdovGk3fmTuu4ze2H7ruKiqsDwBOWo1PsqMDLsH5LTfXE3a5Mck?purpose=inline)

**3. Prioritized Experience Replay**

Samples important experiences more frequently instead of treating every experience equally.

[Yi-Ping Chen' Homepage](https://images.openai.com/static-rsc-4/4DDcN12vCokznWalwoIaRoFH4nbKoWzVl6VnDoedeKh9UKXYWvi-B0IkHKJ_DZ4YQUcpEBgPKf4VyumllnPMCApBE-tmhvXfr1ACT8ASqIdraouREFDm-2JqLR9om6mUvd5beWtDN0hI1Wu7WOTzniYnhIoA945nVCRUCOwHwv4?purpose=inline)

**4. PPO (Proximal Policy Optimization)**

A policy-gradient approach using an actor-critic architecture. A useful alternative to value-based methods.

Eventually, you can also experiment with continuous-action LunarLander:

```
env = gym.make(    "LunarLander-v3",    continuous=True)
```

That changes the action space from four discrete choices to continuous engine-control values. Standard DQN is no longer appropriate; algorithms such as PPO, SAC and TD3 become relevant.

# **10. Your learning roadmap**

Here is the sequence I recommend following.

1. **Understand the environment**
   - Run LunarLander.
   - Inspect observations.
   - Understand actions and rewards.
   - Run a random policy.

   Foundation
2. **Implement traditional Q-Learning**
   - Understand Bellman equations.
   - Implement discretization.
   - Build a Q-table.
   - Implement epsilon-greedy exploration.
   - Observe its limitations.
3. **Implement DQN**
   - Learn PyTorch basics.
   - Build the neural network.
   - Implement experience replay.
   - Implement target networks.
   - Understand backpropagation and loss functions.
4. **Experiment and optimize**
   - Change network architecture.
   - Experiment with learning rates.
   - Change replay buffer size.
   - Experiment with discount factors.
   - Compare learning curves.
5. **Explore advanced RL**
   - Double DQN.
   - Dueling DQN.
   - Prioritized replay.
   - PPO.
   - Continuous control.

# **11. References**

These are useful resources to keep alongside your implementation:

1. [Farama Gymnasium – LunarLander](https://gymnasium.farama.org/environments/box2d/lunar_lander/?utm_source=chatgpt.com) — Environment specification.
2. [Gymnasium tutorials](https://gymnasium.farama.org/tutorials/?utm_source=chatgpt.com) — Environment interaction and examples.
3. [PyTorch tutorials](https://pytorch.org/tutorials/?utm_source=chatgpt.com) — Neural networks and optimization.
4. [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit1/introduction?utm_source=chatgpt.com) — Reinforcement learning concepts and practical implementations.

# **12. Your first practical assignment**

I recommend that you don't immediately jump into DQN.

First, make sure you understand the environment and can explain what the agent is learning.

**Assignment progress**

# **0/10**

Install Gymnasium and Box2D dependencies.

Run LunarLander-v3 with human rendering.

Print and understand all eight observation values.

Identify all four discrete actions.

Run 10 episodes with random actions.

Calculate and print average episode reward.

Explain the Q-Learning Bellman equation in your own words.

Implement state discretization.

Implement the Q-table and epsilon-greedy policy.

Plot the training reward curve.

**The most important principle of this project:**

Don't treat RL as a black-box library where you call `model.learn()` and hope for good results.

Understand how an observation becomes an action, how an action produces a reward, how that experience updates the Q-function, and how repeated updates improve the policy.

If you understand that complete pipeline, you understand the heart of reinforcement learning.