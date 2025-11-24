import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collective_intelligence import CollectiveIntelligence

# --- Simulation Parameters ---
GRID_SIZE = (50, 50)  

# Total number of simulation steps
# for asynchronous updates, this should be >> number of agents to see convergence
NUM_STEPS = 2500000


# The update scheme for the simulation
# 'asynchronous': (Glauber dynamics) one agent updates per step, required for correct sampling from the Boltzmann distribution.
# 'synchronous': All agents update in parallel, which results in a different stationary distribution.
UPDATE_SCHEME = 'asynchronous'

# Corresponds to ζ, the external magnetic field 'h' in the Ising model.
# A value of 0.0 means no external bias.
PRIOR_PRECISIONS = 0.0

# Corresponds to γ, the coupling strength 'J' in the Ising model.
# γ > 0: Ferromagnetic (agents tend to align).
# γ < 0: Antiferromagnetic (agents tend to anti-align).
# A value around 0.44 is the critical point for a 2D lattice; values above it lead to ordered domains.
SENSORY_PRECISIONS = 0.5

# --- Visualization Parameters ---
ANIMATION_FILENAME = "spin_glass_simulation.gif"
# To keep the GIF size manageable, we'll only render a subset of the total frames.
FRAMES_TO_RENDER = 500

def main():
    print("Initializing the collective intelligence system...")

    # 1. Initialize the system
    system = CollectiveIntelligence(
        grid_size=GRID_SIZE,
        prior_precisions=PRIOR_PRECISIONS,
        sensory_precisions=SENSORY_PRECISIONS
    )

    # 2. Run the simulation
    print(f"Running the simulation for {NUM_STEPS} steps using {UPDATE_SCHEME} updates...")
    system.run_simulation(num_steps=NUM_STEPS, update_scheme=UPDATE_SCHEME)
    print("Simulation complete.")

    #3 Create the animation
    print(f"Creating animation with {FRAMES_TO_RENDER} frames...")

    fig, ax = plt.subplots(figsize=(8,8))
    # Initialize the plot with the first frame of the simulation history
    im = ax.imshow(system.history[0], cmap = 'binary', vmin=-1, vmax=1)

    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    # Select a subset of frames to render for the animation
    animation_indices = np.linspace(0, len(system.history)-1, FRAMES_TO_RENDER, dtype=int)

    def update(frame_index):
        # Set the image data to the system state at the current frame index
        im.set_data(system.history[frame_index])
        ax.set_title(f"Step {frame_index}/{NUM_STEPS}", fontsize=12)
        return [im]
    
    # Create the animation
    anim = FuncAnimation(fig, update, frames=animation_indices, blit=True, interval=50)

    # 4. Save the animation 
    print(f"Saving animation to {ANIMATION_FILENAME}...")
    anim.save(ANIMATION_FILENAME, writer='pillow', fps=20)
    print("Animation saved successfully.")
    plt.close()

if __name__ == "__main__":
    main()