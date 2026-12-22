"""Expose the independent checks on every v7.4 offset change, including reversals."""
from babel.chain.guard_cut import WIDTH
from babel.chain.moved_words import MARGIN
from babel.experiments import guard_data, guard_score
from babel.experiments.local_publish import publish


def main():
    publish(guard_data, guard_score, lambda cuts: {"guard": cuts["guard"]}, "guard.json", width=WIDTH, margin=MARGIN)


if __name__ == "__main__":
    main()
