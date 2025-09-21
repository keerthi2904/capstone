import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from config import Config
from src.data_pipeline import ThermalDataPipeline
from src.model import HybridCNNViT
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator

def main():
    """Main execution function"""
    print("=" * 60)
    print("HYBRID CNN-VIT BREAST CANCER DETECTION")
    print("=" * 60)
    
    config = Config()
    config.create_directories()
    
    print(f"Configuration:")
    print(f"  Image Size: {config.IMAGE_SIZE}")
    print(f"  Batch Size: {config.BATCH_SIZE}")
    print(f"  Max Epochs: {config.EPOCHS}")
    print(f"  Learning Rate: {config.LEARNING_RATE}")
    
    print("\n" + "="*60)
    print("STEP 1: DATA PREPARATION")
    print("="*60)
    
    data_pipeline = ThermalDataPipeline(config)
    
    # UPDATE THIS PATH TO YOUR DATASET
    data_dir = r"C:\Users\BOLLINENI KEERTHI\Documents\capstone\data\raw"
    
    if not os.path.exists(data_dir):
        print(f"ERROR: Data directory {data_dir} not found!")
        print("Please update the data_dir path in main.py to point to your dataset")
        return
    
    train_dataset, val_dataset, test_dataset = data_pipeline.prepare_data_splits(data_dir)
    
    print("\n" + "="*60)
    print("STEP 2: MODEL CREATION")
    print("="*60)
    
    #model = HybridCNNViT(config)
    #model.build_model()

    #from src.model import create_hybrid_model
    #model = create_hybrid_model(config, use_pretrained=True)

    print("\n" + "="*60)
    print("STEP 2: MODEL CREATION")
    print("="*60)

    from src.model import HybridCNNViT
    model = HybridCNNViT(config)
    model.build_model()

    print("Hybrid CNN-ViT model created successfully!")
    
    print("Hybrid CNN-ViT model created successfully!")
    
    print("\n" + "="*60)
    print("STEP 3: MODEL TRAINING")
    print("="*60)
    
    trainer = ModelTrainer(model, config)
    history = trainer.train(train_dataset, val_dataset)
    
    trainer.plot_training_history()
    
    print("\n" + "="*60)
    print("STEP 4: MODEL EVALUATION")
    print("="*60)
    
    evaluator = ModelEvaluator(model, config)
    
    val_results = evaluator.evaluate(val_dataset, "Validation")
    test_results = evaluator.evaluate(test_dataset, "Test")
    
    print("\n" + "="*60)
    print("STEP 5: SAVING RESULTS")
    print("="*60)
    
    import pickle
    
    with open(config.RESULTS_DIR / 'evaluation_results.pkl', 'wb') as f:
        pickle.dump({
            'validation_results': val_results,
            'test_results': test_results,
            'training_history': history.history if history else None
        }, f)
    
    model.save(config.MODELS_DIR / 'final_hybrid_model.h5')
    
    print(f"Results saved to: {config.RESULTS_DIR}")
    print(f"Model saved to: {config.MODELS_DIR}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE - FINAL RESULTS")
    print("="*60)
    
    print(f"Validation Accuracy: {val_results['accuracy']:.4f}")
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test AUC Score: {test_results['auc_score']:.4f}")
    
    print("\nAll files saved successfully!")
    print("Check the 'results' folder for plots and detailed metrics.")

if __name__ == "__main__":
    main()