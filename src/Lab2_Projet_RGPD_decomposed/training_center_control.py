# -------------------------- #
# AI Intro Project - Group 9 #
# -------------------------- #

'''
Control code of the entire process of training on the First Party Collection/Use class. 

Authors : Maxim SCHWARTZ and Mathis MANCOIS 
'''

import argparse

from utils.constants import INPUT_CSV, TARGET, LABEL_SEP, SEED
from utils.csv_data_helper import extraction_helper
from train_test_policies_splitting import split_by_policies,instanciate_training_test
from dummy_baseline_evaluation import dummy_baseline_evaluation
from modeling_and_vectorization_pipeline import vectorization_tfidf, tfidf_matrice_structure_analyzer, idf_order
from classifier import classifier_instanciation
from results_interpretation import word_discrimination, confusion_matrix, ROC_curve, predictive_probability_distribution


def training_process(path_segment_csv, show_detail=False):
    # Extract and load tabs
    dataFile = extraction_helper(path_segment_csv, LABEL_SEP, TARGET, show_detail)

    # Train and tests
    X_train, X_test = split_by_policies(dataFile,SEED)
    train, test, X_train, X_test, y_train, y_test = instanciate_training_test(X_train, X_test, dataFile, show_detail)

    # Dummy pipeline
    dummy = dummy_baseline_evaluation(X_train, X_test, y_train, y_test, show_detail)

    # TF-IDF vectorization and logistical regression
    vectorizer, X_train, X_test, words = vectorization_tfidf(train, test, show_detail)
    tfidf_matrice_structure_analyzer(X_train, show_detail)

    # IDF order computation
    idf_order_array = idf_order(vectorizer, words, show_detail)

    # Classifier
    classifier, y_pred = classifier_instanciation(X_train, X_test, y_train, y_test, SEED, show_detail)

    # Redults graphs
    print("\nDisplay interpretation graphics...")
    word_discrimination(classifier, vectorizer, show_detail)
    confusion_matrix(classifier, X_test, y_test)
    predictive_probability_distribution(classifier, X_test, y_test)
    ROC_curve(classifier, X_test, y_test, show_plot=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script machine learning: Grp 9.")
    # TODO: argument path 
    parser.add_argument(
        "--path_segment_csv",
        default=INPUT_CSV,
        action="store",
        type=str,
        help=f"Path to the data segment csv. Default is: {INPUT_CSV}"
    )
    parser.add_argument(
        "--show_detail",
        action="store_true",
        help="Print the different steps of the training."
    )
    
    args = parser.parse_args()

    training_process(args.path_segment_csv, args.show_detail)