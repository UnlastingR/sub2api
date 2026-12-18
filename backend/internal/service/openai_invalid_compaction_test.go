package service

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

const invalidCompactionMessage = "The encrypted content for item cmp_bad could not be verified. Reason: Encrypted content item_id did not match the target item id."
const invalidCompactionPayload = `{"type":"response.create","model":"gpt-6.3-astra","input":[
 {"type":"compaction","id":"cmp_bad","encrypted_content":"bad"},
 {"type":"compaction","id":"cmp_other","encrypted_content":"other"},
 {"type":"reasoning","id":"rs_valid","encrypted_content":"valid","summary":[]},
 {"role":"user","content":"continue"}]}`

func TestInvalidCompactionSelectiveRecovery(t *testing.T) {
	raw := []byte(invalidCompactionPayload)
	var body map[string]any
	require.NoError(t, decodeOpenAIJSONUseNumber(raw, &body))
	digests, ok := recoverRejectedEncryptedItems(raw, body, invalidCompactionMessage)
	require.True(t, ok)
	require.Equal(t, []string{openAIEncryptedContentDigest("bad")}, digests)
	require.Len(t, body["input"], 3)
	for _, tc := range []struct{ raw, msg string }{
		{invalidCompactionPayload, strings.ReplaceAll(invalidCompactionMessage, "cmp_bad", "cmp_missing")},
		{invalidCompactionPayload, invalidCompactionMessage + invalidCompactionMessage},
		{strings.ReplaceAll(invalidCompactionPayload, "cmp_other", "cmp_bad"), invalidCompactionMessage},
		{strings.ReplaceAll(invalidCompactionPayload, `"other"`, `"bad"`), invalidCompactionMessage},
		{invalidCompactionPayload, "The encrypted content for item ??? could not be verified."},
	} {
		d, named := rejectedEncryptedDigests([]byte(tc.raw), tc.msg)
		require.True(t, named)
		require.Empty(t, d)
	}
}

func TestInvalidCompactionHTTPBridge(t *testing.T) {
	for _, tc := range []string{"success", "no_code", "generic", "second_rejection", "unknown_id", "empty_after_strip"} {
		t.Run(tc, func(t *testing.T) {
			reject := func(msg string) *http.Response {
				return &http.Response{StatusCode: 400, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(`{"error":{"code":"invalid_encrypted_content","message":"` + msg + `"}}`))}
			}
			payload := []byte(invalidCompactionPayload)
			msg := invalidCompactionMessage
			if tc == "unknown_id" {
				msg = strings.ReplaceAll(msg, "cmp_bad", "cmp_missing")
			}
			if tc == "empty_after_strip" {
				payload = []byte(`{"type":"response.create","model":"gpt-6.3-astra","input":[{"type":"compaction","id":"cmp_bad","encrypted_content":"bad"}]}`)
			}
			second := reject(strings.ReplaceAll(msg, "cmp_bad", "cmp_other"))
			if tc == "success" || tc == "no_code" {
				second = &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(`data: {"type":"response.completed","response":{"id":"resp_ok","output":[],"usage":{"input_tokens":1,"output_tokens":1}}}` + "\n\n"))}
			}
			first := reject(msg)
			if tc == "no_code" {
				first.Body = io.NopCloser(strings.NewReader(`{"error":{"type":"upstream_error","message":"` + msg + `"},"status":400}`))
			}
			if tc == "generic" {
				first = reject("The encrypted content could not be verified.")
			}
			upstream := &httpUpstreamRecorder{responses: []*http.Response{first, second, reject(msg)}}
			svc := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: upstream}
			account := &Account{ID: 129, Platform: PlatformOpenAI, Type: AccountTypeOAuth, Concurrency: 1}
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			c.Request = httptest.NewRequest(http.MethodGet, "/v1/responses", nil)
			c.Set(openAIWSIngressSessionHashContextKey, "test-session")
			var events []string
			_, err := svc.proxyOpenAIWSHTTPBridgeTurn(context.Background(), c, account, "test", payload, len(payload), "gpt-6.3-astra", "", "", "", "", 1, nil, func(m []byte) error { events = append(events, gjson.GetBytes(m, "type").String()); return nil })
			if tc == "generic" || tc == "unknown_id" {
				require.Empty(t, svc.sessionInvalidEncryptedContentDigests(getOpenAIGroupIDFromContext(c), "test-session"))
			}
			if tc == "unknown_id" || tc == "empty_after_strip" || tc == "generic" {
				require.Len(t, upstream.bodies, 1)
				require.Error(t, err)
				return
			}
			require.Len(t, upstream.bodies, 2)
			retry := upstream.bodies[1]
			require.Equal(t, "other", gjson.GetBytes(retry, "input.0.encrypted_content").String())
			require.Equal(t, "valid", gjson.GetBytes(retry, "input.1.encrypted_content").String())
			require.Equal(t, "continue", gjson.GetBytes(retry, "input.2.content").String())
			if tc == "success" || tc == "no_code" {
				require.NoError(t, err)
				require.Equal(t, []string{"response.completed"}, events)
				invalid := svc.sessionInvalidEncryptedContentDigests(getOpenAIGroupIDFromContext(c), "test-session")
				require.Len(t, invalid, 1)
				require.Contains(t, invalid, openAIEncryptedContentDigest("bad"))
			} else {
				require.Error(t, err)
			}
		})
	}
}
