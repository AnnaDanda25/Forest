import numpy as np
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import export_text
from graphviz import Source
from sklearn.tree import export_graphviz


# =========================
# Pomocnicza klasa węzła drzewa
# =========================
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature  # indeks cechy, po której dzielimy
        self.threshold = threshold  # próg podziału
        self.left = left  # lewe poddrzewo
        self.right = right  # prawe poddrzewo
        self.value = value  # klasa liścia (jeśli to liść)

    def is_leaf(self):
        return self.value is not None


# =========================
# Własne drzewo decyzyjne
# =========================
class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, n_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.root = None

    def fit(self, X, y):
        if self.n_features is None:
            self.n_features = X.shape[1]
        else:
            self.n_features = min(self.n_features, X.shape[1])

        self.root = self._grow_tree(X, y)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_total_features = X.shape
        n_labels = len(np.unique(y))

        if (
            depth >= self.max_depth
            or n_labels == 1
            or n_samples < self.min_samples_split
        ):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        feat_idxs = np.random.choice(n_total_features, self.n_features, replace=False)
        best_feature, best_threshold = self._best_split(X, y, feat_idxs)

        if best_feature is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        left_idxs, right_idxs = self._split(X[:, best_feature], best_threshold)

        if len(left_idxs) == 0 or len(right_idxs) == 0:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)

        return Node(
            feature=best_feature, threshold=best_threshold, left=left, right=right
        )

    def _best_split(self, X, y, feat_idxs):
        best_gain = -1
        split_idx, split_threshold = None, None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)

            for threshold in thresholds:
                gain = self._information_gain(y, X_column, threshold)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_threshold = threshold

        return split_idx, split_threshold

    def _information_gain(self, y, X_column, threshold):
        parent_entropy = self._entropy(y)
        left_idxs, right_idxs = self._split(X_column, threshold)

        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0

        n = len(y)
        n_left, n_right = len(left_idxs), len(right_idxs)

        e_left = self._entropy(y[left_idxs])
        e_right = self._entropy(y[right_idxs])

        child_entropy = (n_left / n) * e_left + (n_right / n) * e_right
        information_gain = parent_entropy - child_entropy
        return information_gain

    def _split(self, X_column, threshold):
        left_idxs = np.argwhere(X_column <= threshold).flatten()
        right_idxs = np.argwhere(X_column > threshold).flatten()
        return left_idxs, right_idxs

    def _entropy(self, y):
        hist = np.bincount(y)
        ps = hist / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])

    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    def _traverse_tree(self, x, node):
        if node.is_leaf():
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)

        return self._traverse_tree(x, node.right)


# =========================
# Własny Random Forest
# =========================
class RandomForest:
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []

    def fit(self, X, y):
        self.trees = []

        for _ in range(self.n_trees):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                n_features=self.n_features,
            )

            X_sample, y_sample = self._bootstrap_sample(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds = np.swapaxes(tree_preds, 0, 1)
        y_pred = np.array(
            [self._most_common_label(tree_pred) for tree_pred in tree_preds]
        )
        return y_pred

    def _bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        idxs = np.random.choice(n_samples, n_samples, replace=True)
        return X[idxs], y[idxs]

    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]


# =========================
# Test na zbiorze Iris
# =========================
if __name__ == "__main__":
    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

    my_forest = RandomForest(
        n_trees=10, max_depth=10, min_samples_split=2, n_features=2
    )

    my_forest.fit(X_train, y_train)
    my_predictions = my_forest.predict(X_test)
    my_accuracy = accuracy_score(y_test, my_predictions)

    print("Własny Random Forest")
    print("Dokładność:", round(my_accuracy * 100, 2), "%")

    sklearn_forest = RandomForestClassifier(
        n_estimators=10, max_depth=10, min_samples_split=2, max_features=2
    )

    sklearn_forest.fit(X_train, y_train)
    sklearn_predictions = sklearn_forest.predict(X_test)
    sklearn_accuracy = accuracy_score(y_test, sklearn_predictions)

    print("\nRandom Forest ze sklearn")
    print("Dokładność:", round(sklearn_accuracy * 100, 2), "%")

    # Wizualizacja pierwszego drzewa w Random Forest
    from sklearn.tree import export_text

    tree_rules = export_text(
        sklearn_forest.estimators_[0], feature_names=iris["feature_names"]
    )
    print("\nWizualizacja drzewa decyzyjnego w Random Forest:")
    print(tree_rules)

    # Wizualizacja drzewa w Graphviz
    from sklearn.tree import export_graphviz
    from graphviz import Source

    dot_data = export_graphviz(
        sklearn_forest.estimators_[0],
        out_file=None,
        feature_names=iris.feature_names,
        class_names=iris.target_names,
        filled=True,
        rounded=True,
    )
    graph = Source(dot_data)
    graph.render("decision_tree")  # Zapisuje jako plik PDF o nazwie "decision_tree.pdf"
    graph.view()  # Otwiera plik w domyślnym programie
