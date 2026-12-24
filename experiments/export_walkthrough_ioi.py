"""The walkthrough export on the IOI prompt, which GPT-2 small completes correctly (" Mary"), for the blog's hero image."""
import sys
sys.argv += ["--prompt", "When Mary and John went to the store, John gave a drink to"]
from export_walkthrough import main  # noqa: E402

if __name__ == "__main__":
    main()
