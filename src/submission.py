import pandas as pd
from pathlib import Path

def generate_submission(cfg, pipeline, X_train, y_train, X_test, test_pass_id):
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    submission = pd.DataFrame({
        'PassengerId': test_pass_id,
        'Survived': predictions.astype(int)
    })

    output_dir = Path(cfg.paths.outputs)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / cfg.submission.filename

    submission.to_csv(output_path, index=False)

    print(f'Submission saved: {output_path}')
    print(submission.head())
    print(f'Shape: {submission.shape}')

    return submission