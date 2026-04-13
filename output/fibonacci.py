"""
This module calculates the Fibonacci sequence up to the nth number.

Author: [Your Name]
Date: [Today's Date]
"""

def calculate_fibonacci(n):
    """
    Calculate the Fibonacci sequence up to the nth number.

    Args:
        n (int): The number of Fibonacci numbers to generate.

    Returns:
        list: A list of Fibonacci numbers up to the nth number.

    Raises:
        ValueError: If n is not a non-negative integer.
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")

    # Handle edge cases
    if n == 0:
        return []
    elif n == 1:
        return [0]
    elif n == 2:
        return [0, 1]

    # Initialize the Fibonacci sequence
    fib_sequence = [0, 1]

    # Generate the Fibonacci sequence up to the nth number
    while len(fib_sequence) < n:
        # Calculate the next Fibonacci number as the sum of the last two numbers
        next_number = fib_sequence[-1] + fib_sequence[-2]
        fib_sequence.append(next_number)

    return fib_sequence


def main():
    # Example usage
    n = 10
    fib_sequence = calculate_fibonacci(n)
    print(f"The Fibonacci sequence up to the {n}th number is: {fib_sequence}")


if __name__ == "__main__":
    main()
