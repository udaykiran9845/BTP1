import requests
import os
import time
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# ========== 🔑 GITHUB TOKENS ==========
TOKENS = ["token"]
token_lock = threading.Lock()
token_index = 0

def get_headers():
    """Rotate tokens safely between threads"""
    global token_index
    with token_lock:
        token = TOKENS[token_index % len(TOKENS)]
        token_index += 1
    return {"Authorization": f"token {token}"}


# ========== 📁 SETTINGS ==========
LANGUAGES = ["C++"]
OUT_DIR = "./C++"
os.makedirs(OUT_DIR, exist_ok=True)
SEARCH_URL = "https://api.github.com/search/repositories"


# ========== 🔍 FETCH TOP REPOS ==========
def get_top_repositories(language, per_page=100):
    params = {
        "q": f"language:{language}",
        "sort": "stars",
        "order": "desc",
        "per_page": per_page,
        "page": 1
    }
    while True:
        r = requests.get(SEARCH_URL, headers=get_headers(), params=params)
        if r.status_code == 403:
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            sleep = max(5, reset - time.time())
            print(f"⏳ Rate limited while fetching repos, sleeping {sleep:.0f}s...")
            time.sleep(sleep)
            continue
        elif r.status_code != 200:
            print(f"❌ Error fetching repos for {language}: {r.status_code}")
            return []
        data = r.json()
        return [repo["full_name"] for repo in data.get("items", [])]


# ========== 💬 FETCH COMMENTS ==========
def fetch_comments(url):
    comments = []
    page = 1
    while True:
        r = requests.get(url, headers=get_headers(), params={"per_page": 100, "page": page})
        if r.status_code == 403:
            reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
            sleep = max(5, reset - time.time())
            print(f"⏳ Rate limited fetching comments, sleeping {sleep:.0f}s...")
            time.sleep(sleep)
            continue
        elif r.status_code != 200:
            break
        data = r.json()
        if not data:
            break
        for item in data:
            comments.append({
                "user": item.get("user", {}).get("login", "unknown"),
                "date": item.get("created_at", "N/A"),
                "body": item.get("body", "").replace("\n", " ").strip()
            })
        page += 1
    return comments


# ========== 💾 SAVE COMMENTS ==========
def save_repo_comments(repo, lang):
    owner, name = repo.split("/")
    out_file = os.path.join(OUT_DIR, f"{lang}_{name}_comments.txt")

    # Skip if already processed
    if os.path.exists(out_file) and os.path.getsize(out_file) > 200:
        return f"⏭ Skipped {repo} (already done)"

    total_comments = 0

    try:
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(f"Repository: {repo}\n\n")

            endpoints = {
                "Issue Comments": f"https://api.github.com/repos/{repo}/issues/comments",
                "Commit Comments": f"https://api.github.com/repos/{repo}/comments",
                "PR Review Comments": f"https://api.github.com/repos/{repo}/pulls/comments",
                "Discussion Comments": f"https://api.github.com/repos/{repo}/discussions/comments"
            }

            for label, url in endpoints.items():
                comments = fetch_comments(url)
                count = len(comments)
                total_comments += count
                f.write(f"\n=== {label} ({count}) ===\n")
                for c in comments:
                    f.write(f"[{c['date']}] {c['user']}: {c['body']}\n")

        # Delete empty files automatically
        if total_comments == 0:
            os.remove(out_file)
            return f"🗑 Deleted empty repo file: {repo}"

        return f"✅ Saved {repo} ({total_comments} comments)"
    except Exception as e:
        return f"❌ Error with {repo}: {e}"


# ========== 🚀 MAIN EXECUTION ==========
for lang in LANGUAGES:
    print(f"\n🌐 Language: {lang}")
    repos = get_top_repositories(lang)

    # 🧵 Parallel processing
    with ThreadPoolExecutor(max_workers=15) as executor:
        futures = [executor.submit(save_repo_comments, repo, lang) for repo in repos]
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"{lang} repos"):
            print(future.result())

print("\n✅ All repositories processed successfully.")

