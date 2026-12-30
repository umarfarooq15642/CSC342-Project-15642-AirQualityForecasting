"""Plot training and validation loss for both LSTM configurations."""

import pandas as pd
import matplotlib.pyplot as plt

history_a = pd.read_csv("results/history_config_a.csv")
history_b = pd.read_csv("results/history_config_b.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, history, name in [
    (axes[0], history_a, "CONFIG_A: LSTM 32 units"),
    (axes[1], history_b, "CONFIG_B: LSTM 64 units"),
]:
    ax.plot(history["loss"], label="Training Loss")
    ax.plot(history["val_loss"], label="Validation Loss")
    ax.set_title(name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (scaled)")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle("LSTM Training and Validation Loss Comparison")
plt.tight_layout()

plt.savefig(
    "results/training_validation_loss.png",
    dpi=300,
    bbox_inches="tight"
)

print("Saved: results/training_validation_loss.png")
print("\nCONFIG_A history:")
print(history_a.tail(3).to_string(index=False))
print("\nCONFIG_B history:")
print(history_b.tail(3).to_string(index=False))
