import gymnasium as gym

def run():

    env = gym.make(
        "LunarLander-v3",
        render_mode="human"
    )

    obs, info = env.reset(seed=42)

    print(f"Obs: {obs}.")
    print(f"Obs shape: {env.observation_space.shape}")

    print(f"Action space: {env.action_space}")

    for episode in range(3):
        obs, info = env.reset()

        total_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):

            action = 0 # env.action_space.sample()

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

            # print(f"terminated = {terminated}")
            # print(f"truncated = {truncated}")

        print(f"Episode reward: {total_reward}")

    env.close()


# uv run -m src.1_lunar_lander_env
if __name__ == "__main__":
    run()
