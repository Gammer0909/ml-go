package ngram

import (
	"math/rand"
	"strings"
)

type NGramModel struct {
	Text      string
	N         int
	Model     map[string][]string
	ModelNOne map[string][]string
}

func NewModel(text string, n int) NGramModel {

	mB := makeModel(text, n)

	m1 := makeModel(text, 1)

	return NGramModel{
		Text:      text,
		N:         n,
		Model:     mB,
		ModelNOne: m1,
	}

}

func makeModel(text string, n int) map[string][]string {

	model := make(map[string][]string)

	tokens := strings.Fields(text)
	for i := 0; i <= (len(tokens) - n - 1); i++ {
		context := tokens[i : i+n]
		next := tokens[i+n]
		key := strings.Join(context, " ")
		model[key] = append(model[key], next)
	}

	return model
}

func (m NGramModel) Generate(context []string, cap int) string {

	ret := make([]string, len(context))
	copy(ret, context)

	for i := 0; i <= cap; i++ {
		key := strings.Join(context, " ")
		next := ""

		nextPossible := m.Model[key]
		if len(nextPossible) == 0 {
			newest := context[len(context)-1]

			if len(newest) == 0 {
				break
			}

			nPos := m.ModelNOne[newest]

			next = nPos[rand.Intn(len(nPos))]

			continue
		} else {
			// fmt.Printf("Next Possible: %q\n", nextPossible)
			next = nextPossible[rand.Intn(len(nextPossible))]
		}

		if next == "" {
			break
		}

		context = append(context[1:], next)
		ret = append(ret, next)
		// fmt.Printf("Ret: %s\n", strings.Join(ret, " "))
	}

	return strings.Join(ret, " ")
}
