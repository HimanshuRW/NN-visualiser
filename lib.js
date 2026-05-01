let dataset = [];
let min_x = -2;
let max_x = 1.7;
// const learningRate = 0.167;
const learningRate = 0.1;
const no_of_points = 70;
const equation = "x**4 - 3*x**2 + x";
const noise = 0.2;
const hiddenLayerSize = 4; // Adjustable number of hidden layer nodes

// Sigmoid function
function sigmoid(x) {
    if (x > 20) return 1;
    if (x < -20) return 0;
    return 1 / (1 + Math.exp(-x));
}

// Parse and evaluate polynomial equation
function evaluatePolynomial(equation, x) {
    return eval(equation.replace(/x/g, `(${x})`));
}

// Generate dataset based on a given polynomial equation string
function generateDataset(equation, numPoints, range) {
    dataset = [];
    for (let i = 0; i < numPoints; i++) {
        const x = Math.random() * (range[1] - range[0]) + range[0];
        let y = evaluatePolynomial(equation, x) + ((Math.random() - 0.5) * noise);
        dataset.push({ x, y });
    }
}

generateDataset(equation, no_of_points, [min_x, max_x]);

class Node {
    constructor(no_of_inputs, activation) {
        this.weights = Array.from({ length: no_of_inputs }, () => Math.random() * 4 - 2);
        this.bias = Math.random() * 2 - 1;
        this.activation = activation;
    }

    forward_pass(inputs) {
        this.inputs = inputs;
        this.output = this.bias;
        for (let i = 0; i < this.weights.length; i++) {
            this.output += this.weights[i] * inputs[i];
        }
        if (this.activation) {
            this.output = sigmoid(this.output);
        }
        return this.output;
    }

    update_weight(error) {
        const factor = this.activation ? this.output * (1 - this.output) : 1;
        for (let i = 0; i < this.weights.length; i++) {
            this.weights[i] += learningRate * error * this.inputs[i] * factor;
        }
        this.bias += learningRate * error * factor;
    }
}

// Initialize hidden layer nodes and output node
const hiddenLayer = Array.from({ length: hiddenLayerSize }, () => new Node(1, true));
const outputNode = new Node(hiddenLayerSize, false);

// Calculate output of the neural network
function calculateOutputs(x) {
    const hiddenOutputs = hiddenLayer.map(node => node.forward_pass([x]));
    const y = outputNode.forward_pass(hiddenOutputs);
    return { hiddenOutputs, y };
}

// Train the network on a single data point
function train(point) {
    const { x, y: target } = point;
    const { hiddenOutputs, y } = calculateOutputs(x);

    const error = target - y;

    // Update output node weights
    outputNode.update_weight(error);

    // Backpropagate error to hidden layer
    hiddenLayer.forEach((node, index) => {
        node.update_weight(error * outputNode.weights[index]);
    });
}

// Plotting function
function plotNetworkOutputs() {
    const xValues = Array.from({ length: 100 }, (_, i) => i / 100 * (max_x - min_x) + min_x);
    
    const hiddenTraces = hiddenLayer.map((node, index) => ({
        x: xValues,
        y: xValues.map(x => node.forward_pass([x])),
        mode: 'lines',
        name: `h${index + 1}`,
        line: { width: 2 }
    }));
    
    const outputTrace = {
        x: xValues,
        y: xValues.map(x => calculateOutputs(x).y),
        mode: 'lines',
        name: 'Output',
        line: { color: 'yellow', width: 2 }
    };
    
    const datasetTrace = {
        x: dataset.map(point => point.x),
        y: dataset.map(point => point.y),
        mode: 'markers',
        name: 'Dataset',
        marker: { color: 'white', size: 6 }
    };
    
    const layout = {
        title: 'Neural Network Output',
        xaxis: { title: 'x', color: '#FFFFFF' },
        yaxis: { title: 'y', color: '#FFFFFF' },
        plot_bgcolor: '#222222',
        paper_bgcolor: '#222222',
        font: { color: '#FFFFFF' },
        showlegend: true
    };
    
    Plotly.newPlot('plot', [datasetTrace, outputTrace, ...hiddenTraces], layout);
}

function engine(){
    for (const point of dataset) {
        train(point);
    }
    plotNetworkOutputs();
    requestAnimationFrame(engine);
}

// Spacebar event to train on press
document.body.addEventListener('keydown', (event) => {
    if (event.code === 'Space') {
        engine();
    }
});

plotNetworkOutputs(); // Initial plot
