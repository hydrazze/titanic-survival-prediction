import matplotlib.pyplot as plt
from src.feature_importance import get_feature_importance

def plot_history(train_loss, val_loss, val_accuracy):
    epochs = range(1, len(train_loss) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Loss
    ax1.plot(epochs, train_loss, label='Train loss', color='blue')
    ax1.plot(epochs, val_loss, label='Val loss', color='orange')

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend(loc='upper left')
    ax1.grid(alpha=0.3)

    # Accuracy
    ax2 = ax1.twinx()

    ax2.plot(epochs, val_accuracy, label='Val accuracy', color='green')
    ax2.set_ylabel('Accuracy')
    ax2.set_ylim(0, 1)
    ax2.legend(loc='upper right')

    plt.title('DNN Training History')
    plt.tight_layout()
    plt.show()
    

def barh_feature_importance(importance):
    for method in ['Split', 'Gain']:
        ax = (
            importance[method]
            .sort_values(ascending=True)
            .plot.barh(
                figsize=(9, 6),
                color='steelblue',
                width=0.6,
                title=f'Feature Importance ({method})'
            )
        )

        ax.set_xlabel('Relative importance')
        ax.set_ylabel('Feature')

        plt.tight_layout()
        plt.show()