package vectorize

import (
	"math"
	"regexp"
	"strings"
)

func Vectorize(documents []string) (map[int]map[string]float64, map[string]float64) {

	termFrequencies := make(map[int]map[string]float64)

	for i, d := range documents {
		termFrequencies[i] = CalcTF(Tokenize(d))
	}

	tfWordValues := make(map[int]map[string]float64)

	for i, m := range termFrequencies {
		docFrequencies := make(map[string]float64)
		docLength := len(Tokenize(documents[i]))

		for word, freq := range m {
			docFrequencies[word] = float64(freq) / float64(docLength)
		}
		tfWordValues[i] = docFrequencies
	}

	// compute inverse document frequency
	documentFrequencies := make(map[string]int)
	for _, d := range documents {
		seen := make(map[string]bool)
		for _, word := range Tokenize(d) {
			if !seen[word] {
				documentFrequencies[word]++
				seen[word] = true
			}
		}
	}

	inverseDocFreq := make(map[string]float64)
	for word, freq := range documentFrequencies {
		n := len(documents)
		idf := math.Log(float64(n) / float64(freq))
		inverseDocFreq[word] = idf
	}

	vectorized := make(map[int]map[string]float64) // doc -> word -> tfidf

	for i, words := range tfWordValues {
		// tfIDF calculated version of `doc`
		tfIDFCalc := make(map[string]float64)
		for word, freq := range words {
			tfIDF := freq * inverseDocFreq[word]
			tfIDFCalc[word] = tfIDF
		}
		vectorized[i] = tfIDFCalc
	}

	return vectorized, inverseDocFreq

}

func CalcTF(tokens []string) map[string]float64 {

	ret := make(map[string]float64)

	for _, token := range tokens {
		if _, ok := ret[token]; ok {
			ret[token]++
			continue
		}
		ret[token] = 1
	}
	return ret
}

var punctuationRegex = regexp.MustCompile(`[^\w\s]`)

func Tokenize(doc string) []string {
	cleaned := punctuationRegex.ReplaceAllString(strings.ToLower(doc), "")
	upper := strings.Fields(cleaned)
	lower := make([]string, 0)
	for _, w := range upper {
		lower = append(lower, strings.ToLower(w))
	}
	return lower
}

func checkInMap(vals map[string]int, key string) bool {

	_, ret := vals[key]
	return ret

}
