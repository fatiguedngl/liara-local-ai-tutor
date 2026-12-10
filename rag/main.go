// Offline RAG runner: query -> embedding -> sqlite-vec (top-2) -> llama-server (stream) -> benchmark.
// Local inference daemons (embeddings :8081, generation :8080) are started by /etc/profile.d/start-ai.sh.
package main

import (
	"bufio"
	"bytes"
	"database/sql"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	sqlite_vec "://github.com/asg017/sqlite-vec"
	_ "://github.com/mattn/go-sqlite3"
)

const (
	queryPrefix = "Represent this sentence for searching relevant passages: "
	topK        = 2
	// Cosine distance = 1 - cos. Above this threshold, skip LLM generation to prevent hallucinations.
	maxDist = 0.55

	sysPrompt = `You are an offline first-aid assistant. Answer ONLY using the CONTEXT below. ` +
		`If the CONTEXT does not contain the answer, reply exactly: ` +
		`"No matching protocol found. Call local emergency services." ` +
		`Give short numbered steps. Never invent doses, drugs or procedures.`

	noMatch = "No matching protocol found. Call local emergency services."
)

type chunk struct {
	Topic, Text string
	Dist        float64
}

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

var (
	embedURL = env("EMBED_URL", "http://127.0.0.1:8081")
	genURL   = env("GEN_URL", "http://127.0.0.1:8080")
)

func embed(text string) ([]float32, error) {
	body, _ := json.Marshal(map[string]any{"input": text})
	resp, err := http.Post(embedURL+"/v1/embeddings", "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var r struct {
		Data []struct {
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&r); err != nil {
		return nil, err
	}
	if len(r.Data) == 0 || len(r.Data[0].Embedding) != 384 {
		return nil, fmt.Errorf("unexpected embedding response")
	}
	return r.Data[0].Embedding, nil
}

func search(db *sql.DB, vec []float32) ([]chunk, error) {
	blob, err := sqlite_vec.SerializeFloat32(vec)
	if err != nil {
		return nil, err
	}
	rows, err := db.Query(`
		SELECT c.topic, c.text, v.distance
		FROM (SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?) v
		JOIN chunks c ON c.id = v.rowid
		ORDER BY v.distance`, blob, topK)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []chunk
	for rows.Next() {
		var c chunk
		if err := rows.Scan(&c.Topic, &c.Text, &c.Dist); err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	return out, rows.Err()
}

// generate streams tokens to stdout and extracts tokens/sec from llama-server timings.
func generate(prompt string) (float64, error) {
	body, _ := json.Marshal(map[string]any{
		"prompt":       prompt,
		"n_predict":    256,
		"temperature":  0.1,
		"stream":       true,
		"cache_prompt": true,
		"stop":         []string{"<|endoftext|>", "<|user|>", "<|system|>"},
	})
	resp, err := http.Post(genURL+"/completion", "application/json", bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	var tps float64
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var ev struct {
			Content string `json:"content"`
			Stop    bool   `json:"stop"`
			Timings struct {
				PredictedPerSecond float64 `json:"predicted_per_second"`
			} `json:"timings"`
		}
		if json.Unmarshal([]byte(line[6:]), &ev) != nil {
			continue
		}
		fmt.Print(ev.Content)
		if ev.Stop {
			tps = ev.Timings.PredictedPerSecond
		}
	}
	fmt.Println()
	return tps, sc.Err()
}

func cpuModel() string {
	f, err := os.Open("/proc/cpuinfo")
	if err != nil {
		return "unknown"
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if strings.HasPrefix(sc.Text(), "model name") {
			if i := strings.Index(sc.Text(), ":"); i >= 0 {
				return strings.TrimSpace(sc.Text()[i+1:])
			}
		}
	}
	return "unknown"
}

func freeRAMMB() int {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var kb int
		if n, _ := fmt.Sscanf(sc.Text(), "MemAvailable: %d kB", &kb); n == 1 {
			return kb / 1024
		}
	}
	return 0
}

func answer(db *sql.DB, q string) {
	t0 := time.Now()
	vec, err := embed(queryPrefix + q)
	if err != nil {
		fmt.Println("embed error:", err)
		return
	}
	tEmbed := time.Since(t0)

	t1 := time.Now()
	chunks, err := search(db, vec)
	if err != nil {
		fmt.Println("search error:", err)
		return
	}
	tSearch := time.Since(t1)

	var tps float64
	if len(chunks) == 0 || chunks[0].Dist > maxDist {
		fmt.Println("\n" + noMatch)
	} else {
		var ctx strings.Builder
		fmt.Println("\nSources:")
		for i, c := range chunks {
			fmt.Printf("  [%d] %s (dist %.3f)\n", i+1, c.Topic, c.Dist)
			fmt.Fprintf(&ctx, "[%d]\n%s\n\n", i+1, c.Text)
		}
		// Falcon3-Instruct chat template (BOS token is added automatically by llama-server).
		prompt := fmt.Sprintf("<|system|>\n%s<|endoftext|>\n<|user|>\nCONTEXT:\n%s\nQuestion: %s<|endoftext|>\n<|assistant|>\n",
			sysPrompt, ctx.String(), q)
		fmt.Println("\nAnswer:")
		tps, err = generate(prompt)
		if err != nil {
			fmt.Println("generate error:", err)
		}
	}

	fmt.Println("\n+-------------------- BENCHMARK --------------------")
	fmt.Printf("| CPU            : %s\n", cpuModel())
	fmt.Printf("| Binaries       : %s\n", env("RAG_VARIANT", "n/a"))
	fmt.Printf("| Free RAM       : %d MB\n", freeRAMMB())
	fmt.Printf("| Query embed    : %d ms\n", tEmbed.Milliseconds())
	fmt.Printf("| RAG Search     : %.2f ms\n", float64(tSearch.Microseconds())/1000)
	fmt.Printf("| Tokens/sec     : %.2f\n", tps)
	fmt.Println("+---------------------------------------------------")
}

func main() {
	sqlite_vec.Auto() // Register vec0 extension for all new SQLite connections.
	db, err := sql.Open("sqlite3", "file:"+env("RAG_DB", "/opt/ai/db/red_cross.db")+"?mode=ro")
	if err != nil {
		fmt.Println("db error:", err)
		os.Exit(1)
	}
	defer db.Close()

	fmt.Println("Offline first-aid assistant. Type a question (English), or 'exit'.")
	in := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("\nQuestion> ")
		if !in.Scan() {
			return
		}
		q := strings.TrimSpace(in.Text())
		switch q {
		case "":
			continue
		case "exit", "quit":
			return
		}
		answer(db, q)
	}
}
