#include "../src/std_includes.h"
#include "../src/matrix.h"
#include "../src/function.h"
#include "../src/layer.h"
#include "../src/network.h"
#include "../src/optimizer.h"

int main(){
    // test backpropagation correctness
    srand(time(NULL));
    size_t hiddenSize[] = {2};
    void (*hiddenActivations[])(Matrix*) = {sigmoid};
    Network* network = createNetwork(2, 1, hiddenSize, hiddenActivations, 2, softmax);
    float** data = (float**)malloc(sizeof(float*) * 1);
    data[0] = (float*)malloc(sizeof(float*) * 2);
    data[0][0] = 1;
    data[0][1] = 0;
    DataSet* dataR = createDataSet(1, 2, data);
    network->connections[0]->weights->data[0] = .5;
    network->connections[0]->weights->data[1] = 1;
    network->connections[0]->weights->data[2] = -1.5;
    network->connections[0]->weights->data[3] = .25;
    network->connections[1]->weights->data[0] = .25;
    network->connections[1]->weights->data[1] = 1;
    network->connections[1]->weights->data[2] = -.5;
    network->connections[1]->weights->data[3] = -1;
    forwardPassDataSet(network, dataR);
    assert(network->layers[2]->input->data[0] >= .474 && network->layers[2]->input->data[0] <= .475);
    assert(network->layers[2]->input->data[1] >= .520 && network->layers[2]->input->data[1] <= .530);

    float** classes = (float**)malloc(sizeof(float*) * 1);
    classes[0] = (float*)malloc(sizeof(float*) * 2);
    classes[0][0] = 0;
    classes[0][1] = 1;
    DataSet* classR = createDataSet(1, 2, classes);

    batchGradientDescent(network, dataR, classR, CROSS_ENTROPY_LOSS, dataR->rows, 1, 0, 0, 0, 1, 0, 1);
    assert(network->connections[1]->weights->data[0] <= -.04 &&  network->connections[1]->weights->data[0] >= -.05);
    assert(network->connections[1]->weights->data[1] >= 1.29 &&  network->connections[1]->weights->data[1] <= 1.30);
    assert(network->connections[1]->weights->data[2] <= -.84 &&  network->connections[1]->weights->data[2] >= -.85);
    assert(network->connections[1]->weights->data[3] <= -.65 &&  network->connections[1]->weights->data[3] >= -.66);
    assert(network->connections[0]->weights->data[0] >= .58 &&  network->connections[0]->weights->data[0] <= .59);
    assert(network->connections[0]->weights->data[1] >= .94 &&  network->connections[0]->weights->data[1] <= .96);
    assert(network->connections[0]->weights->data[2] <= -1.4 &&  network->connections[0]->weights->data[2] >= -1.6);
    assert(network->connections[0]->weights->data[3] >= .24 &&  network->connections[0]->weights->data[3] <= .25);

    destroyDataSet(dataR);
    destroyDataSet(classR);
    destroyNetwork(network);

    // test on XOR ([off on] ordering)
    int i;
    data = (float**)malloc(sizeof(float*) * 4);
    for (i = 0; i < 4; i++){
        data[i] = (float*)malloc(sizeof(float) * 2);
    }
    data[0][0] = 0;
    data[0][1] = 0;
    data[1][0] = 0;
    data[1][1] = 1;
    data[2][0] = 1;
    data[2][1] = 0;
    data[3][0] = 1;
    data[3][1] = 1;
    DataSet* trainingData = createDataSet(4, 2, data);
    classes = (float**)malloc(sizeof(float*) * 4);
    for (i = 0; i < 4; i++){
        classes[i] = (float*)malloc(sizeof(float) * 2);
        classes[i][0] = (data[i][0] == 0 && data[i][1] == 0) || (data[i][0] == 1 && data[i][1] == 1) ? 1 : 0;
        classes[i][1] = classes[i][0] == 1 ? 0 : 1;
    }
    DataSet* trainingClasses = createDataSet(4, 2, classes);

    size_t hiddenSize2[] = {3};
    void (*hiddenActivations2[])(Matrix*) = {tanH};
    Network* network2 = createNetwork(2, 1, hiddenSize2, hiddenActivations2, 2, softmax);

    printf("\nTESTING ON XOR:\n");
    printf("Starting accuracy of %f\n", accuracy(network2, trainingData, trainingClasses));
    batchGradientDescent(network2, trainingData, trainingClasses, CROSS_ENTROPY_LOSS, trainingData->rows, .3, 0, .01, .9, 1000, 1, 1);
    printf("Final accuracy of %f\n", accuracy(network2, trainingData, trainingClasses));

    // test on above or below y=x^2 [x y ordering] [below above ordering]
    float** dataF = (float**)malloc(sizeof(float*) * 100);
    for (i = 0; i < 100; i++){
        dataF[i] = (float*)malloc(sizeof(float) * 2);
        dataF[i][0] = 1.0 * (i + 1) * (rand() % 50);
        dataF[i][1] = 1.0 * (i + 1) * (rand() % 50);
    }
    DataSet* trainingDataF = createDataSet(100, 2, dataF);
    float** classesF = (float**)malloc(sizeof(float*) * 100);
    for (i = 0; i < 100; i++){
        classesF[i] = (float*)malloc(sizeof(float) * 2);
        classesF[i][0] = dataF[i][0] * dataF[i][0] <= dataF[i][1] ? 1 : 0;
        classesF[i][1] = classesF[i][0] == 1 ? 0 : 1;
    }
    DataSet* trainingClassesF = createDataSet(100, 2, classesF);

    size_t hiddenSizeF[] = {3};
    void (*hiddenActivationsF[])(Matrix*) = {tanH};
    Network* networkF = createNetwork(2, 1, hiddenSizeF, hiddenActivationsF, 2, softmax);

    printf("\nTESTING ON PARABOLA:\n");
    printf("Starting accuracy of %f\n", accuracy(networkF, trainingDataF, trainingClassesF));
    batchGradientDescent(networkF, trainingDataF, trainingClassesF, CROSS_ENTROPY_LOSS, 20, .01, 0, .01, .5, 1000, 1, 1);
    printf("Final accuracy of %f\n", accuracy(networkF, trainingDataF, trainingClassesF));

    // test on regression on y=x^2 + 15
    float** dataReg = (float**)malloc(sizeof(float*) * 1000);
    for (i = 0; i < 1000; i++){
        dataReg[i] = (float*)malloc(sizeof(float) * 1);
        dataReg[i][0] = rand() % 20;
    }
    DataSet* trainingDataReg = createDataSet(1000, 1, dataReg);
    float** classesReg = (float**)malloc(sizeof(float*) * 1000);
    for (i = 0; i < 1000; i++){
        classesReg[i] = (float*)malloc(sizeof(float) * 1);
        classesReg[i][0] = dataReg[i][0] * dataReg[i][0] + 15;
    }
    DataSet* trainingClassesReg = createDataSet(1000, 1, classesReg);
    
    size_t hiddenSizeReg[] = {20};
    void (*hiddenActivationsReg[])(Matrix*) = {relu};
    Network* networkReg = createNetwork(1, 1, hiddenSizeReg, hiddenActivationsReg, 1, linear);
    
    printf("\nTESTING ON PARABOLA REGRESSION:\n");
    float** oneEx = (float**)malloc(sizeof(float*));
    oneEx[0] = (float*)malloc(sizeof(float));
    oneEx[0][0] = 5.0;
    DataSet* oneExData = createDataSet(1, 1, oneEx);
    forwardPassDataSet(networkReg, oneExData);
    printf("Initially maps 5 to %f but should map to 40\n", networkReg->layers[networkReg->numLayers - 1]->input->data[0]);
    batchGradientDescent(networkReg, trainingDataReg, trainingClassesReg, MEAN_SQUARED_ERROR, 20, .01, 0, .001, .9, 500, 1, 1);
    forwardPassDataSet(networkReg, oneExData);
    printf("After training maps 5 to %f but should map to 40\n", networkReg->layers[networkReg->numLayers - 1]->input->data[0]);

    // test parameter set
    ParameterSet params = {networkReg, trainingDataReg, trainingClassesReg, MEAN_SQUARED_ERROR, 20, .01, 0, .001, .9, 200, 1, 1};
    printf("\n");
    optimize(params);
    
    destroyDataSet(trainingData);
    destroyDataSet(trainingClasses);
    destroyNetwork(network2);
    destroyDataSet(trainingDataF);
    destroyDataSet(trainingClassesF);
    destroyNetwork(networkF);
    destroyDataSet(oneExData);
    destroyDataSet(trainingDataReg);
    destroyDataSet(trainingClassesReg);
    destroyNetwork(networkReg);

    // deterministic multi-hidden-layer & 0-hidden-layer multi-batch parity against scalar reference
    {
        size_t hs[] = {9, 8};
        Activation ha[] = {sigmoid, relu};
        Network* netOpt = createNetwork(6, 2, hs, ha, 4, softmax);
        Network* netRef = createNetwork(6, 2, hs, ha, 4, softmax);
        for (size_t c = 0; c < netOpt->numConnections; c++){
            Matrix* w1 = netOpt->connections[c]->weights;
            Matrix* b1 = netOpt->connections[c]->bias;
            for (size_t idx = 0; idx < w1->rows * w1->cols; idx++){
                w1->data[idx] = (float)(((int)(idx * 7 + c * 13) % 19) - 9) * 0.05f;
            }
            for (size_t idx = 0; idx < b1->cols; idx++){
                b1->data[idx] = (float)(((int)(idx * 3 + c) % 7) - 3) * 0.05f;
            }
            copyValuesInto(w1, netRef->connections[c]->weights);
            copyValuesInto(b1, netRef->connections[c]->bias);
        }

        float** dx = (float**)malloc(sizeof(float*) * 4);
        float** dy = (float**)malloc(sizeof(float*) * 4);
        for (size_t r = 0; r < 4; r++){
            dx[r] = (float*)malloc(sizeof(float) * 6);
            dy[r] = (float*)calloc(4, sizeof(float));
            for (size_t c = 0; c < 6; c++){
                dx[r][c] = (float)(((int)(r * 11 + c * 5) % 13) - 6) * 0.25f;
            }
            dy[r][r % 4] = 1.0f;
        }
        DataSet* dsX = createDataSet(4, 6, dx);
        DataSet* dsY = createDataSet(4, 4, dy);

        // 2 batches of size 2 across 3 epochs forces WTi refresh between batches
        batchGradientDescent(netOpt, dsX, dsY, CROSS_ENTROPY_LOSS, 2, 0.2f, 0.0f, 0.01f, 0.5f, 3, 0, 0);

        // explicit scalar reference matching Cranium's batchGradientDescent update equations
        Matrix* dWi_last[3];
        Matrix* dbi_last[3];
        for (size_t c = 0; c < 3; c++){
            dWi_last[c] = createMatrixZeroes(netRef->connections[c]->weights->rows, netRef->connections[c]->weights->cols);
            dbi_last[c] = createMatrixZeroes(1, netRef->connections[c]->bias->cols);
        }
        for (int ep = 1; ep <= 3; ep++){
            size_t bstart = ((size_t)(ep - 1) % 2) * 2;
            Matrix* dWi_avg[3];
            Matrix* dbi_avg[3];
            for (size_t c = 0; c < 3; c++){
                dWi_avg[c] = createMatrixZeroes(netRef->connections[c]->weights->rows, netRef->connections[c]->weights->cols);
                dbi_avg[c] = createMatrixZeroes(1, netRef->connections[c]->bias->cols);
            }
            for (size_t ex = bstart; ex < bstart + 2; ex++){
                Matrix* in = createMatrixZeroes(1, 6);
                memcpy(in->data, dsX->data[ex], sizeof(float) * 6);
                forwardPass(netRef, in);
                Matrix* err[4];
                err[0] = NULL;
                for (size_t l = 1; l < 4; l++){
                    err[l] = createMatrixZeroes(1, netRef->layers[l]->size);
                }
                for (size_t j = 0; j < 4; j++){
                    err[3]->data[j] = netRef->layers[3]->input->data[j] - dsY->data[ex][j];
                }
                for (int l = 2; l >= 1; l--){
                    Matrix* w = netRef->connections[l]->weights;
                    float (*deriv)(float) = activationDerivative(netRef->layers[l]->activation);
                    for (size_t j = 0; j < netRef->layers[l]->size; j++){
                        float sum = 0.0f;
                        for (size_t k = 0; k < w->cols; k++){
                            sum += err[l + 1]->data[k] * getMatrix(w, j, k);
                        }
                        err[l]->data[j] = sum * deriv(netRef->layers[l]->input->data[j]);
                    }
                }
                for (size_t l = 1; l < 4; l++){
                    Matrix* fromIn = netRef->connections[l - 1]->from->input;
                    for (size_t r = 0; r < fromIn->cols; r++){
                        for (size_t c = 0; c < err[l]->cols; c++){
                            dWi_avg[l - 1]->data[r * err[l]->cols + c] += fromIn->data[r] * err[l]->data[c];
                        }
                    }
                    for (size_t c = 0; c < err[l]->cols; c++){
                        dbi_avg[l - 1]->data[c] += err[l]->data[c];
                    }
                    destroyMatrix(err[l]);
                }
                destroyMatrix(in);
            }
            for (size_t c = 0; c < 3; c++){
                scalarMultiply(dWi_avg[c], 0.2f / 4.0f);
                scalarMultiply(dbi_avg[c], 0.2f / 4.0f);
                Matrix* reg = copy(netRef->connections[c]->weights);
                scalarMultiply(reg, 0.01f);
                addTo(reg, dWi_avg[c]);
                destroyMatrix(reg);
                scalarMultiply(dWi_last[c], 0.5f);
                scalarMultiply(dbi_last[c], 0.5f);
                addTo(dWi_last[c], dWi_avg[c]);
                addTo(dbi_last[c], dbi_avg[c]);
                scalarMultiply(dWi_avg[c], -1.0f);
                scalarMultiply(dbi_avg[c], -1.0f);
                addTo(dWi_avg[c], netRef->connections[c]->weights);
                addTo(dbi_avg[c], netRef->connections[c]->bias);
                copyValuesInto(dWi_avg[c], dWi_last[c]);
                copyValuesInto(dbi_avg[c], dbi_last[c]);
                scalarMultiply(dWi_last[c], -1.0f);
                scalarMultiply(dbi_last[c], -1.0f);
                destroyMatrix(dWi_avg[c]);
                destroyMatrix(dbi_avg[c]);
            }
        }
        for (size_t c = 0; c < 3; c++){
            Matrix* w1 = netOpt->connections[c]->weights;
            Matrix* w2 = netRef->connections[c]->weights;
            for (size_t idx = 0; idx < w1->rows * w1->cols; idx++){
                assert(fabsf(w1->data[idx] - w2->data[idx]) <= 1e-5f);
            }
            Matrix* b1 = netOpt->connections[c]->bias;
            Matrix* b2 = netRef->connections[c]->bias;
            for (size_t idx = 0; idx < b1->cols; idx++){
                assert(fabsf(b1->data[idx] - b2->data[idx]) <= 1e-5f);
            }
            destroyMatrix(dWi_last[c]);
            destroyMatrix(dbi_last[c]);
        }

        // also verify 0-hidden-layer training runs cleanly with batchSize > 1
        Network* netNoHidden = createNetwork(6, 0, NULL, NULL, 4, softmax);
        batchGradientDescent(netNoHidden, dsX, dsY, CROSS_ENTROPY_LOSS, 2, 0.1f, 0.0f, 0.0f, 0.0f, 2, 0, 0);
        forwardPassDataSet(netNoHidden, dsX);
        for (size_t idx = 0; idx < 4 * 4; idx++){
            assert(!isnan(getOuput(netNoHidden)->data[idx]));
        }

        destroyNetwork(netNoHidden);
        destroyNetwork(netOpt);
        destroyNetwork(netRef);
        destroyDataSet(dsX);
        destroyDataSet(dsY);
    }

    return 0;
}