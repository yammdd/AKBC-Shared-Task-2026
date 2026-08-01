import requests
from tqdm import tqdm


class TpuClient:
    def __init__(self, api_url, timeout=1200):
        base_url = api_url.rstrip("/")
        for suffix in ("/generate_batch", "/generate"):
            if base_url.endswith(suffix):
                base_url = base_url[: -len(suffix)]
                break
        self.generate_url = f"{base_url}/generate"
        self.generate_batch_url = f"{base_url}/generate_batch"
        self.timeout = timeout
        self.server_model = self._check_health(base_url)

    @staticmethod
    def _check_health(base_url):
        try:
            resp = requests.get(f"{base_url}/health", timeout=20)
            resp.raise_for_status()
            info = resp.json()
            model = info.get("model", "?")
            print(f"TPU API client -> {base_url} (server model: {model})")
            return model
        except Exception as e:
            print(f"TPU API client -> {base_url}")
            print(f"  [warn] /health unreachable ({e}) — check the tunnel URL "
                  f"and that the server cell is running")
            return None

    def _payload(self, user_text, system_text, max_new_tokens, temperature,
                 top_p, stop, use_chat_template, seed):
        payload = {
            "question": user_text,
            "system_prompt": system_text or "",
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "repetition_penalty": 1.0,
            "use_chat_template": use_chat_template,
            "seed": seed,
        }
        if stop:
            payload["stop"] = stop
        return payload

    def _generate_single(self, payload):
        try:
            resp = requests.post(self.generate_url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json().get("answer", "").strip()
        except Exception as e:
            print(f"  [warn] /generate failed: {e}")
            return ""

    def generate_batch(self, user_texts, system_text=None, max_new_tokens=512,
                       temperature=0.0, top_p=0.95, stop=None,
                       use_chat_template=False, batch_size=16, seed=None,
                       desc="generate"):
        if not user_texts:
            return []

        results = []
        pbar = tqdm(total=len(user_texts), desc=desc)
        for i in range(0, len(user_texts), batch_size):
            chunk = user_texts[i:i + batch_size]
            payloads = [
                self._payload(t, system_text, max_new_tokens, temperature,
                              top_p, stop, use_chat_template, seed)
                for t in chunk
            ]
            answers = None
            try:
                resp = requests.post(self.generate_batch_url,
                                     json={"requests": payloads},
                                     timeout=self.timeout)
                resp.raise_for_status()
                answers = resp.json().get("answers", [])
                if len(answers) != len(chunk):
                    raise ValueError(
                        f"batch size mismatch: sent {len(chunk)}, got {len(answers)}")
            except Exception as e:
                print(f"  [warn] /generate_batch failed ({e}); "
                      f"falling back to single requests for this chunk")
                answers = [self._generate_single(p) for p in payloads]

            results.extend(a.strip() for a in answers)
            pbar.update(len(chunk))
        pbar.close()
        return results