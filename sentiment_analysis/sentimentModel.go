package sentimentanalysis

import (
	"encoding/json"
	"fmt"
	"math"
	"ml-go/vectorize"
)

type SentimentModel struct {
	Weights map[string]float64
	Bias    float64
	IDF     map[string]float64
}

func NewModel(idf map[string]float64) *SentimentModel {
	return &SentimentModel{
		Weights: make(map[string]float64),
		Bias:    0.0,
		IDF:     idf,
	}
}

func FromJSON(jsonString []byte) *SentimentModel {
	var ret SentimentModel
	err := json.Unmarshal(jsonString, &ret)
	if err != nil {
		fmt.Println("Error loading model: ", err)
		return nil
	}
	return &ret
}

func (m *SentimentModel) Predict(doc map[string]float64) float64 {

	z := m.Bias

	for word, tfidf := range doc {
		z += tfidf * m.Weights[word]
	}
	return sigmoid(z)

}

func (m *SentimentModel) PredictText(text string) float64 {
	tokens := vectorize.Tokenize(text)
	tf := vectorize.CalcTF(tokens)
	doc := make(map[string]float64)
	for word, freq := range tf {
		doc[word] = freq * m.IDF[word]
	}
	return m.Predict(doc)
}

func sigmoid(z float64) float64 {
	return 1 / (1 + math.Exp(-z))
}
