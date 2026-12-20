# backprop-by-hand

Backpropagation with every derivative written out, on the smallest network that still has a hidden layer: 2 inputs, 2 tanh hidden units, 1 linear output. No autograd. The analytic gradients are checked against numerical gradients, then the same hand-written backward pass trains the network on XOR.

Companion demo for the BlogLLM article "Backpropagation by Hand: One Neuron, Every Derivative": https://blogllm.com/p/dl-backpropagation-by-hand

## Run it

```bash
pip install numpy matplotlib
python3 main.py
```

The run is deterministic (fixed seed 3) and takes about a second. It prints the forward pass, each chain-rule step, the gradient check table, training checkpoints, final XOR predictions, and saves the loss curve to `results.png`.

## What the run actually prints

Forward pass on x = [1, 1], target y = 0:

```text
z1 = W1[0,0]*x0 + W1[0,1]*x1 + b1[0] = (-0.828702)*1.0 + (-0.526379)*1.0 + (-0.811743) = -2.166823
z2 = W1[1,0]*x0 + W1[1,1]*x1 + b1[1] = (0.602549)*1.0 + (0.164324)*1.0 + (-0.133746) = 0.633127
h1 = tanh(z1) = -0.974101
h2 = tanh(z2) = 0.560202
a = W2[0]*h1 + W2[1]*h2 + b2 = (-0.041897)*(-0.974101) + (-0.680522)*(0.560202) + (0.469154) = 0.128737
L = 0.5*(a - y)^2 = 0.008287
```

Gradient check, analytic against central difference with eps = 1e-6, for all 9 parameters:

```text
parameter            analytic          numerical     abs diff
W1[0,0]       -0.000275772015    -0.000275772016    9.060e-13
W1[1,0]       -0.060114615537    -0.060114615539    1.968e-12
W2[0]         -0.125402788886    -0.125402788885    1.226e-12
b2[0]          0.128737005492     0.128737005489    3.306e-12
max abs diff = 3.306e-12 < 1e-6 : PASS
```

(The full table with all 9 parameters prints when you run it. Four rows are shown here.)

Training on the 4 XOR patterns, full batch gradient descent, learning rate 0.1, 2000 epochs:

```text
start      loss = 1.563412e-01
epoch 500  loss = 6.971293e-02
epoch 1000 loss = 4.736940e-04
final      loss = 2.486994e-11  (after 2000 epochs)

x = (0, 0)  target = 0  prediction = 0.000005  class = 0
x = (0, 1)  target = 1  prediction = 0.999994  class = 1
x = (1, 0)  target = 1  prediction = 0.999994  class = 1
x = (1, 1)  target = 0  prediction = 0.000010  class = 0
All 4 XOR patterns correct: PASS
```

![XOR training loss curve](results.png)

## Limits

- One tiny network and 4 training points. This proves the gradient math, not that hand-written backprop scales. Real frameworks automate exactly this bookkeeping.
- XOR with 2 hidden units can stall in a local minimum. With these settings seeds 1 and 2 stall near loss 0.0625; seed 3, used here, converges. Change `SEED` in `main.py` to see the stall.
- The output is linear and the loss is squared error, chosen so every derivative stays simple. Classification in practice usually uses a sigmoid or softmax output with cross-entropy loss.
- Gradient checking with finite differences is a debugging tool for tiny networks. It needs one extra forward pass per parameter, so it does not scale to large models.

## Sources

- Rumelhart, Hinton and Williams, "Learning representations by back-propagating errors", Nature, 1986: https://www.nature.com/articles/323533a0
- Michael Nielsen, Neural Networks and Deep Learning, chapter 2, "How the backpropagation algorithm works": http://neuralnetworksanddeeplearning.com/chap2.html
