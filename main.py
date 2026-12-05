from lib.mlengine import Network
from PIL import Image
import numpy as np
import csv

def createImage(prediction):
    im = Image.new('RGB',(28,28),1)
    number = 0
    for y in range(28):
        for x in range(28):
            im.putpixel((x,y),(int(prediction[number]),int(prediction[number]),int(prediction[number])))
            number+=1
    im.save('./NUMBER.jpg')

inputs = []
outputs = []
with open('./Train.csv','r') as trainingData:
    spamreader,tempInput = csv.reader(trainingData),[]
    for i in spamreader:
        tempInput.append(i)
    tempInput = tempInput[1:]
    for i in tempInput[:5000]:
        outputs.append(list(map(float,i[:1])))
        for j in range(len(i)):
            i[j] = float(i[j])/255
        inputs.append(list(map(float,i[1:])))
    for i in range(len(outputs[:5000])):
        currentOutput = outputs[i][0]
        outputs[i] = [0,0,0,0,0,0,0,0,0,0]
        outputs[i][int(currentOutput)] = 1
prediction = np.array([])
with open('./test.csv','r') as trainingData:
    spamreader,tempInput,first = csv.reader(trainingData),[],0
    for i in spamreader:
        if first==1:
            tempInput.append(list(map(float,i)))
        else:first+=1
    prediction = tempInput[1:]

prediction = prediction[145] #Change Image
createImage(prediction)
print("dataprocessing done")
network = Network([784,10,10],inputs,outputs,True)
network.initializeParameters()
network.setLearningRate(0.1)
network.trainModel(5000)
print("Training done")



for i in range(len(prediction)):
    prediction[i] = [prediction[i]/255]


prediction = network.predict(np.array(prediction))
softmax = network.softmax(prediction)
print(network.weights)

maxVal = 0

for i in range(len(softmax)):
    if softmax[i][0] > softmax[maxVal][0]:
        maxVal = i

print("Prediction: ", maxVal)
