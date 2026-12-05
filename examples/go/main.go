// Command similarity prints the cosine similarity of every pair of texts,
// calling tinyembed through cgo.
//
// It finds tinyembed with pkg-config, so point PKG_CONFIG_PATH at an
// installed copy (cmake --install BUILD --prefix PREFIX):
//
//	PKG_CONFIG_PATH=PREFIX/lib/pkgconfig go run . MODEL TEXT [TEXT...]
package main

/*
#cgo pkg-config: tinyembed
#include <stdlib.h>
#include <tinyembed/tinyembed.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"unsafe"
)

// Embedder holds a loaded model and a context to run it.
type Embedder struct {
	model      *C.te_model
	ctx        *C.te_context
	Dimensions int
}

func check(status C.te_status) error {
	if status != C.TE_OK {
		return errors.New(C.GoString(C.te_status_string(status)))
	}
	return nil
}

// Load loads a .temb model and creates a context with the given thread count
// (0 means one thread per CPU).
func Load(path string, threads int) (*Embedder, error) {
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	e := &Embedder{}
	if err := check(C.te_model_load(cpath, &e.model)); err != nil {
		return nil, fmt.Errorf("cannot load %s: %w", path, err)
	}
	e.Dimensions = int(C.te_model_get_config(e.model).hidden_size)
	if err := check(C.te_context_create(e.model, 0, &e.ctx)); err != nil {
		e.Close()
		return nil, err
	}
	if err := check(C.te_context_set_threads(e.ctx, C.size_t(threads))); err != nil {
		e.Close()
		return nil, err
	}
	return e, nil
}

// Embed returns one normalized embedding per text.
func (e *Embedder) Embed(texts []string) ([][]float32, error) {
	n := len(texts)
	if n == 0 {
		return nil, nil
	}
	// The C function reads the texts during the call only; C memory keeps cgo's pointer rules simple.
	cTexts := unsafe.Slice((**C.char)(C.malloc(C.size_t(n)*C.size_t(unsafe.Sizeof((*C.char)(nil))))), n)
	cSizes := unsafe.Slice((*C.size_t)(C.malloc(C.size_t(n)*C.size_t(unsafe.Sizeof(C.size_t(0))))), n)
	defer C.free(unsafe.Pointer(&cTexts[0]))
	defer C.free(unsafe.Pointer(&cSizes[0]))
	for i, text := range texts {
		cTexts[i] = C.CString(text)
		cSizes[i] = C.size_t(len(text))
	}
	defer func() {
		for _, p := range cTexts {
			C.free(unsafe.Pointer(p))
		}
	}()

	out := make([]float32, n*e.Dimensions)
	status := C.te_embed_batch(e.ctx, &cTexts[0], &cSizes[0], C.size_t(n),
		(*C.float)(unsafe.Pointer(&out[0])), C.size_t(len(out)))
	if err := check(status); err != nil {
		return nil, err
	}
	vectors := make([][]float32, n)
	for i := range vectors {
		vectors[i] = out[i*e.Dimensions : (i+1)*e.Dimensions]
	}
	return vectors, nil
}

// Close releases the context and the model.
func (e *Embedder) Close() {
	C.te_context_free(e.ctx)
	C.te_model_free(e.model)
	e.ctx, e.model = nil, nil
}

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "usage: similarity MODEL TEXT [TEXT...]")
		os.Exit(2)
	}
	embedder, err := Load(os.Args[1], 1)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	defer embedder.Close()

	texts := os.Args[2:]
	vectors, err := embedder.Embed(texts)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Printf("tinyembed %s, %d dimensions\n", C.GoString(C.te_version()), embedder.Dimensions)
	for i := range texts {
		for j := i + 1; j < len(texts); j++ {
			// The embeddings are normalized: their dot product is the cosine similarity.
			var cosine float64
			for d := range vectors[i] {
				cosine += float64(vectors[i][d]) * float64(vectors[j][d])
			}
			fmt.Printf("%.4f  %q / %q\n", cosine, texts[i], texts[j])
		}
	}
}
