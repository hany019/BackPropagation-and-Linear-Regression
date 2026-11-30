# Backpropagation from scratch vs multiple linear regression

Course assignment for the MSc in Artificial Intelligence, Universitat Rovira i Virgili.

A backpropagation neural network written from scratch in Python (NumPy), with online weight updates and momentum, used for regression. It is compared with multiple linear regression from scikit-learn.

## Files
- `A1-BackP.py`: the neural network, training loop, testing and error plots. Activations: sigmoid, relu, linear, tanh.
- `GeneratData.py`: writes `params.csv`, a grid of parameters (activation sigmoid or tanh, epochs 500 / 1000 / 5000, learning rate 0.02 / 0.05 / 0.1, momentum 0.5 / 0.9, 4 / 5 / 6 layers).
- `A1-turbine.txt`, `A1-synthetic.txt`, `A1-admission.txt`: the datasets.
- `params-*.txt`: the parameters used for each dataset.

## Results
A related write-up of this method (preprocessing, results and discussion) is in the `A1` repository: https://github.com/hany019/A1 (file `A1-FaltaosHany-ParadePatilKuldeep.docx`). That report uses turbine, synthetic and real-estate data, so its numbers are not copied here.

## How to run
1. `pip install numpy matplotlib scikit-learn`
2. Check the options with `python A1-BackP.py -h`, then run it with a dataset file and a parameters file.
