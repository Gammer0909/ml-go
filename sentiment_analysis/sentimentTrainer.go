package sentimentanalysis

import (
	"encoding/json"
	"fmt"
	"ml-go/vectorize"
	"os"
)

type SentimentTrainer struct {
	VectorizedDocs map[int]map[string]float64
	Labels         map[int]int
	Model          *SentimentModel
}

func NewTrainer(documents []string, trainingLabels map[int]int) *SentimentTrainer {
	vectorizedDocs, idf := vectorize.Vectorize(documents)

	return &SentimentTrainer{
		VectorizedDocs: vectorizedDocs,
		Labels:         trainingLabels,
		Model:          NewModel(idf),
	}
}

func (t *SentimentTrainer) Fit(numEpochs int) {

	learningRate := 0.1
	lambda := 0.1

	for epoch := 0; epoch < numEpochs; epoch++ {

		for docID, doc := range t.VectorizedDocs {
			prediction := t.Model.Predict(doc)
			actual := t.Labels[docID]

			err := prediction - float64(actual)
			for word, tfidf := range doc {
				gradient := err*tfidf + lambda*t.Model.Weights[word]
				t.Model.Weights[word] -= learningRate * gradient
			}
			t.Model.Bias -= learningRate * err
		}

	}
}

func (t *SentimentTrainer) WriteWeights(path string) {
	// create file
	file, err := os.Create(path)
	if err != nil {
		fmt.Println("Error saving model: ", err)
		return
	}
	defer file.Close()

	jsonOut, err := json.MarshalIndent(t.Model, "", "  ")
	if err != nil {
		fmt.Println("Error marshalling model: ", err)
		return
	}

	file.Write(jsonOut)
}
