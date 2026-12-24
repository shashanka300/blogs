def first_split(reference: list[int], generated: list[int]) -> int:
    """How many tokens match before the two answers part ways."""
    for step, (a, b) in enumerate(zip(reference, generated)):
        if a != b:
            return step
    return min(len(reference), len(generated))


if __name__ == "__main__":
    print(first_split([5, 8, 2, 9], [5, 8, 7, 9]))   # 2
    print(first_split([5, 8, 2], [5, 8, 2]))         # 3: never split
