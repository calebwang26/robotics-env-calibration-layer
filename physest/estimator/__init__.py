"""The learned mass estimator (tracker item B7).

Predicts how heavy an object is from what Part B has when search finds
nothing: its measured size, its category &, in stage 2, a photo.

    metrics    the error measures used by prior work on ABO-500
    data       training / validation / test splits of the ABO table
    baselines  median-density baselines (no learning)
    head       the small trained network & its training loop
    embed      stage 2: photos -> frozen image-encoder embeddings, cached
    estimate   predictions -> mass in kg -> the shared ObjectEstimate format
    run        command line: train everything & print the results table
"""
