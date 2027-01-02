#include "../src/std_includes.h"
#include "../src/matrix.h"
#include "../src/function.h"
#include "../src/layer.h"
#include "../src/network.h"

int main(){
    // test network creation
    srand(time(NULL));
    size_t hiddenSize[] = {3, 5};
    void (*hiddenActivations[])(Matrix*) = {sigmoid, relu};
    Network* network = createNetwork(5, 2, hiddenSize, hiddenActivations, 4, softmax);
    assert(network->numLayers == 4 && network->numConnections == 3); 
    assert(network->layers[0]->size == 5);
    assert(network->layers[1]->size == 3);
    assert(network->layers[2]->size == 5);
    assert(network->layers[3]->size == 4);

    // test forward pass
    float** example_data = (float**)malloc(sizeof(float*) * 2);
    example_data[0] = (float*)malloc(sizeof(float) * 5);
    example_data[1] = (float*)malloc(sizeof(float) * 5);
    int i, j;
    for (i = 0; i < 5; i++){
        example_data[0][i] = (i + 1.0) / 2;
        example_data[1][i] = (i + 1.5) / 2;
    }
    DataSet* example = createDataSet(2, 5, example_data);
    forwardPassDataSet(network, example);

    // test cross-entropy loss
    float* A_data = (float*)malloc(sizeof(float) * 3 * 3);
    for (i = 0; i < 3; i++){
        for (j = 0; j < 3; j++){
            A_data[i * 3 + j] = i + j;
        }
    }
    float** B_data = (float**)malloc(sizeof(float*) * 3);
    for (i = 0; i < 3; i++){
        B_data[i] = (float*)malloc(sizeof(float) * 3);
        for (j = 0; j < 3; j++){
            B_data[i][j] = i + j;
        }
    }
    Matrix* predictM = createMatrix(3, 3, A_data);
    DataSet* actual = createDataSet(3, 3, B_data);
    assert(crossEntropyLoss(NULL, predictM, actual, 0) <= 0.001);

    // test prediction
    float* predict_data = (float*)malloc(sizeof(float) * 5);
    predict_data[0] = 0.1;
    predict_data[1] = 0.2;
    predict_data[2] = 0.7;
    predict_data[3] = 0;
    predict_data[4] = 0;
    Matrix* predictData = createMatrix(1, 5, predict_data);
    destroyMatrix(network->layers[3]->input);
    network->layers[3]->input = predictData;
    int* prediction = predict(network);
    assert(prediction[0] == 2);
    free(prediction);

    // test serialization
    saveNetwork(network, "network.pkl");
    Network* fromFile = readNetwork("network.pkl");
    assert(network->numLayers == fromFile->numLayers);
    assert(network->numConnections == fromFile->numConnections);
    assert(equals(network->connections[0]->weights, fromFile->connections[0]->weights) == 1);
    assert(equals(network->connections[1]->weights, fromFile->connections[1]->weights) == 1);
    assert(equals(network->connections[2]->weights, fromFile->connections[2]->weights) == 1);
    assert(equals(network->connections[0]->bias, fromFile->connections[0]->bias) == 1);
    assert(equals(network->connections[1]->bias, fromFile->connections[1]->bias) == 1);
    assert(equals(network->connections[2]->bias, fromFile->connections[2]->bias) == 1);

    // test everything but without hidden layers
    Network* networkNoHidden = createNetwork(5, 0, NULL, NULL, 4, softmax);
    forwardPassDataSet(networkNoHidden, example);
    saveNetwork(networkNoHidden, "network2.pkl");
    Network* fromFile2 = readNetwork("network2.pkl");
    assert(networkNoHidden->numLayers == fromFile2->numLayers);
    assert(networkNoHidden->numConnections == fromFile2->numConnections);
    assert(equals(networkNoHidden->connections[0]->weights, fromFile2->connections[0]->weights) == 1);
    assert(equals(networkNoHidden->connections[0]->bias, fromFile2->connections[0]->bias) == 1);

    // test destroy
    destroyMatrix(predictM);
    destroyDataSet(actual);
    destroyDataSet(example);
    destroyNetwork(network);
    destroyNetwork(fromFile);
    destroyNetwork(networkNoHidden);
    destroyNetwork(fromFile2);

    // test forwardPass buffer reuse across shape transitions, non-zero bias, and self-pass
    {
        size_t hs[] = {8};
        Activation ha[] = {relu};
        Network* net = createNetwork(4, 1, hs, ha, 3, linear);
        for (size_t c = 0; c < net->numConnections; c++){
            Matrix* w = net->connections[c]->weights;
            Matrix* b = net->connections[c]->bias;
            for (size_t idx = 0; idx < w->rows * w->cols; idx++){
                w->data[idx] = (float)(((int)(idx * 3 + c * 5) % 9) - 4) * 0.25f;
            }
            for (size_t idx = 0; idx < b->cols; idx++){
                b->data[idx] = (float)((int)idx - 2) * 0.125f;
            }
        }

        // 1-row pass, 3-row pass, 1-row pass, then self-pass using layers[0]->input
        size_t batchSizes[] = {1, 3, 1};
        for (size_t bi = 0; bi < 3; bi++){
            size_t rows = batchSizes[bi];
            Matrix* in = createMatrixZeroes(rows, 4);
            for (size_t r = 0; r < rows * 4; r++){
                in->data[r] = (float)(((int)(r * 5 + bi) % 11) - 5) * 0.25f;
            }
            forwardPass(net, in);
            Matrix* got = getOuput(net);
            assert(got->rows == rows && got->cols == 3);

            // reference calculation
            Matrix* h1 = multiply(in, net->connections[0]->weights);
            Matrix* h1b = addToEachRow(h1, net->connections[0]->bias);
            relu(h1b);
            Matrix* out = multiply(h1b, net->connections[1]->weights);
            Matrix* outb = addToEachRow(out, net->connections[1]->bias);
            for (size_t idx = 0; idx < rows * 3; idx++){
                assert(fabsf(got->data[idx] - outb->data[idx]) <= 1e-5f);
            }
            if (bi == 2){
                Matrix* snap = copy(got);
                forwardPass(net, net->layers[0]->input);
                for (size_t idx = 0; idx < rows * 3; idx++){
                    assert(fabsf(getOuput(net)->data[idx] - snap->data[idx]) <= 1e-5f);
                }
                destroyMatrix(snap);
            }
            destroyMatrix(h1);
            destroyMatrix(h1b);
            destroyMatrix(out);
            destroyMatrix(outb);
            destroyMatrix(in);
        }
        destroyNetwork(net);
    }

    return 0;
}