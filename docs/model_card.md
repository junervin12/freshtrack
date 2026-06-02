# Model Card: FreshTrack Electronic-Nose Food Quality Classifier

## Intended use

This model supports research-grade simulation of electronic-nose based food-quality monitoring and smart-packaging decision support. It is designed for retrospective analysis and reproducible simulation using the public beef-quality e-nose dataset. It is not a certified food-safety instrument and should not be used as the sole basis for operational food rejection or release decisions.

## Dataset

- Source: Mendeley Data electronic-nose beef-quality dataset under uncontrolled ambient conditions.
- Sensor variables: MOS gas sensors MQ135, MQ136, MQ2, MQ3, MQ4, MQ5, MQ6, MQ7, MQ8, and MQ9, plus temperature and humidity.
- Target harmonization: the original labels are mapped to harmonized quality-status classes: Fresh, Acceptable, Warning, and Spoiled.

## Final modeling protocol

- Primary validation protocol: class-wise temporal blocked validation.
- Windowing strategy: non-overlapping time windows.
- Best model: LightGBM.
- Best window size: 15 minutes.

## Final reported performance

- Accuracy: 0.800
- Weighted F1-score: 0.826
- Macro F1-score: 0.620
- Balanced accuracy: 0.671
- Matthews correlation coefficient: 0.540
- Macro ROC-AUC: 0.839

## Key explainability findings

SHAP and feature-importance results indicate that humidity, MQ4, MQ8, MQ2, and MQ7 contribute strongly to the final classifier. These results should be interpreted in the context of uncontrolled ambient conditions, where environmental variables can influence sensor responses.

## Limitations

The model performs strongly for the Spoiled class but is less reliable for early-stage differentiation between Fresh and Acceptable classes because of class imbalance and overlapping sensor responses. External validation with independent storage experiments and laboratory reference measurements is required before operational deployment.
