import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

class ModelEvaluator:
    def __init__(self, model, config):
        self.model = model
        self.config = config
    
    def evaluate(self, test_dataset, dataset_name="Test"):
        """Comprehensive model evaluation"""
        print(f"\nEvaluating on {dataset_name} dataset...")
        
        y_pred_proba = self.model.predict(test_dataset)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        y_true = []
        for _, batch_labels in test_dataset:
            y_true.extend(np.argmax(batch_labels.numpy(), axis=1))
        y_true = np.array(y_true)
        
        accuracy = np.mean(y_pred == y_true)
        auc_score = roc_auc_score(y_true, y_pred_proba[:, 1])
        
        print("\nClassification Report:")
        print(classification_report(
            y_true, y_pred,
            target_names=['Benign', 'Malignant'],
            digits=4
        ))
        
        print(f"\nOverall Metrics:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc_score:.4f}")
        
        cm = confusion_matrix(y_true, y_pred)
        self.plot_confusion_matrix(cm, ['Benign', 'Malignant'])
        self.plot_roc_curve(y_true, y_pred_proba[:, 1])
        
        return {
            'accuracy': accuracy,
            'auc_score': auc_score,
            'confusion_matrix': cm,
            'classification_report': classification_report(y_true, y_pred, output_dict=True),
            'predictions': {
                'y_true': y_true,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
        }
    
    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                plt.text(j+0.5, i+0.7, f'({cm_percent[i,j]:.1f}%)', 
                        ha='center', va='center', fontsize=10, color='red')
        
        plt.tight_layout()
        plt.savefig(str(self.config.RESULTS_DIR / 'confusion_matrix.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, y_true, y_pred_proba):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC Curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic (ROC)', fontsize=16)
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(str(self.config.RESULTS_DIR / 'roc_curve.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()