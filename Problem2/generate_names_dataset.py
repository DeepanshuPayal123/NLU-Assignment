"""
================================================================================
NAME DATASET GENERATION SCRIPT
CSL 7640: NLU - Assignment 2, Problem 2, Task 0

Generates 1000 Indian names from a curated list and syllable combinations.
Saves to TrainingNames.txt

Author: B23CS1012
================================================================================
"""

import os
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_indian_names():
    """Generates 1000 Indian names from curated lists + syllable combinations."""
    print("=" * 60)
    print("TASK-0: DATASET GENERATION")
    print("=" * 60)

    male_names = [
        "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh",
        "Ayaan", "Krishna", "Ishaan", "Shaurya", "Atharva", "Advik", "Pranav",
        "Advaith", "Aarush", "Kabir", "Ritvik", "Anirudh", "Dhruv", "Arnav",
        "Laksh", "Samarth", "Dev", "Ranbir", "Rohan", "Yash", "Harsh",
        "Parth", "Ansh", "Virat", "Rudra", "Darsh", "Veer", "Shivansh",
        "Neel", "Tanmay", "Ishan", "Kunal", "Sahil", "Manav", "Karan",
        "Aryan", "Nikhil", "Varun", "Akash", "Rahul", "Vikram", "Siddharth",
        "Mohit", "Rajesh", "Suresh", "Mahesh", "Ramesh", "Ganesh", "Dinesh",
        "Naresh", "Harish", "Girish", "Satish", "Nitish", "Hitesh", "Ritesh",
        "Jitesh", "Mitesh", "Paresh", "Lokesh", "Rakesh", "Mukesh", "Yogesh",
        "Amitabh", "Abhishek", "Ankit", "Ajay", "Vijay", "Sanjay", "Jai",
        "Aakash", "Deepak", "Pradeep", "Sandeep", "Kuldeep", "Randeep",
        "Mandeep", "Hardeep", "Sukhdeep", "Jaideep", "Pradeesh", "Rajat",
        "Sumit", "Amit", "Lalit", "Rohit", "Vinit", "Puneet", "Navneet",
        "Manjeet", "Gurjeet", "Surjeet", "Harjeet", "Ranjeet", "Diljeet",
        "Kamal", "Gopal", "Ujjwal", "Kushal", "Vishal", "Nishant", "Hemant",
        "Vedant", "Siddhant", "Prashant", "Arjit", "Punit", "Vinod", "Pramod",
        "Manoj", "Saroj", "Birendra", "Surendra", "Narendra", "Devendra",
        "Rajendra", "Mahendra", "Virendra", "Jogendra", "Upendra", "Dhirendra",
        "Chandra", "Ravindra", "Jitendra", "Gajendra", "Bhupendra", "Shailendra",
        "Aman", "Raman", "Chaman", "Pawan", "Shravan", "Jiwan", "Mohan",
        "Sohan", "Kishan", "Darshan", "Bhushan", "Roshan", "Shan",
        "Tejas", "Ojas", "Surya", "Indra", "Shiva", "Vishnu", "Govind",
        "Madhav", "Keshav", "Raghav", "Sagar", "Gaurav", "Sourav", "Anurag",
        "Chirag", "Neeraj", "Pankaj", "Shankar", "Bhaskar", "Tushar", "Omkar",
        "Venkatesh", "Ramachandran", "Krishnamurthy", "Raghunath", "Dhananjay",
    ]

    female_names = [
        "Aadhya", "Aanya", "Saanvi", "Ananya", "Isha", "Pari", "Anika",
        "Navya", "Diya", "Myra", "Sara", "Aisha", "Divya", "Priya",
        "Riya", "Siya", "Nisha", "Trisha", "Disha", "Tara",
        "Swara", "Kiara", "Meera", "Neha", "Sneha", "Pooja", "Shruti",
        "Smriti", "Preeti", "Deepti", "Jyoti", "Aarti", "Bharti",
        "Shakti", "Kriti", "Nandini", "Ragini", "Roshni", "Mohini",
        "Nalini", "Kamini", "Yamini", "Padmini", "Ashwini", "Varshini",
        "Harshini", "Darshini", "Vaishnavi", "Gayatri", "Savitri",
        "Lakshmi", "Saraswati", "Parvati", "Durga", "Sita", "Radha",
        "Gita", "Rukmini", "Anjali", "Sonali", "Rupali",
        "Shefali", "Vaishali", "Payal", "Komal", "Sonal",
        "Ujjwala", "Shweta", "Kavita", "Sunita", "Anita", "Vinita",
        "Savita", "Rita", "Geeta", "Archana", "Vandana", "Sadhana",
        "Rachana", "Kalpana", "Sapna", "Swapna", "Aparna",
        "Aditi", "Smita", "Amita", "Sujata", "Renuka", "Deepika",
        "Radhika", "Chandrika", "Mallika", "Anamika", "Garima", "Pratima",
        "Rashmi", "Laxmi", "Bhumi", "Ruhi", "Juhi", "Janvi",
        "Tanvi", "Manvi", "Avani", "Gauri", "Madhuri", "Naina",
        "Sahana", "Simran", "Jasleen", "Harleen", "Amreen",
        "Zara", "Zoya", "Sana", "Hina", "Fiza",
    ]

    all_names = list(set(male_names + female_names))

    # Generate additional names using Indian phonological patterns
    prefixes = ["Aa", "An", "Ar", "Bh", "Ch", "Dh", "Dev", "Ga", "Ha", "In",
                "Ja", "Ka", "La", "Ma", "Na", "Om", "Pa", "Ra", "Sa", "Sh",
                "Su", "Ta", "Ud", "Va", "Vi", "Ya", "Ni", "Pr", "Sri", "Pu",
                "Gu", "Ru", "Ku", "Di", "Mi", "Ri", "Hi", "Ji", "Si", "Ti"]
    suffixes_m = ["av", "an", "it", "esh", "aj", "ik", "am", "ar", "al", "ath",
                  "ith", "ush", "ash", "ish", "ant", "eet", "un", "in", "raj",
                  "dev", "deep", "jeet", "nath", "pal", "veer", "ram", "das", "yan"]
    suffixes_f = ["ya", "vi", "ni", "ka", "ti", "ta", "na", "ra", "la", "ma",
                  "shi", "sri", "li", "ki", "ha", "ja", "sa",
                  "ika", "ita", "ini", "ani", "avi", "esha", "isha", "ina", "ali"]

    random.seed(42)
    generated_extra = set()
    while len(all_names) + len(generated_extra) < 1000:
        prefix = random.choice(prefixes)
        suffix = random.choice(suffixes_m if random.random() < 0.5 else suffixes_f)
        name = (prefix + suffix).capitalize()
        if name not in all_names and name not in generated_extra and len(name) >= 3:
            generated_extra.add(name)

    all_names = list(set(all_names) | generated_extra)
    random.shuffle(all_names)
    all_names = all_names[:1000]

    # Save
    path = os.path.join(BASE_DIR, "TrainingNames.txt")
    with open(path, 'w', encoding='utf-8') as f:
        for name in all_names:
            f.write(name + '\n')

    print(f"  Generated {len(all_names)} Indian names")
    print(f"  Saved to: {path}")
    print(f"  Samples: {all_names[:10]}")
    return all_names


if __name__ == "__main__":
    generate_indian_names()
