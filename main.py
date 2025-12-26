import nltk
from nltk import CFG, ChartParser, RecursiveDescentParser, ShiftReduceParser
from nltk.tree import Tree
import pymorphy3

nltk.download('punkt')

morph = pymorphy3.MorphAnalyzer()

sentences = [
    "Маленькая девочка играет с мячом.",
    "Погода была дождливая сегодня.",
    "Павел был в замке сладостей вчера!",
    "Сладкая конфета оказалась невкусной.",
    "Стелла растроена ввиду неудавшегося спектакля.",
    "Новые одноклассники вернулись в родные края!"
]

grammar_1 = CFG.fromstring("""
    S -> SG PG
    SG -> N | NA N
    PG -> V | V O | V P O | V NA | V AD | V P O AD | V NA AD | V P O OA AD | V P NA O
    N -> 'девочка' | 'погода' | 'павел' | 'конфета' | 'стелла' | 'одноклассники'
    NA -> 'маленькая' | 'сладкая' | 'новые' | 'дождливая' | 'невкусной' | 'неудавшегося' | 'родные' 
    V -> 'играет' | 'была' | 'был' | 'оказалась' | 'растроена' | 'вернулись'
    P -> 'с' | 'в' | 'ввиду'
    O -> 'мячом' | 'замке' | 'спектакля' | 'края'
    OA -> 'сладостей' 
    AD -> 'сегодня' | 'вчера'
""")

grammar_2 = CFG.fromstring("""
    PR -> V | V KTO | V KTO CHTO | V KTO GDE | V KTO KOGDA | V POCHEMU KTO | V CHTO KTO | V CHTO KOGDA | V KAKAYA KOGDA KTO | V GDE CHTO KOGDA KTO | V GDE KOGDA KTO

    KTO -> N | PRIL_SUBS 
    CHTO -> SUSH_DOP | NA
    GDE -> PREDL_MESTO
    KOGDA -> NAR_VREMYA
    POCHEMU -> PREDL_PRICHINA

    PRIL_SUBS -> NA N 
    SUSH_DOP -> P O | P NA O
    KAKAYA -> NA
    PREDL_MESTO -> P O OA
    NAR_VREMYA -> AD
    PREDL_PRICHINA -> P NA O

    N -> 'девочка' | 'погода' | 'павел' | 'конфета' | 'стелла' | 'одноклассники'
    NA -> 'маленькая' | 'сладкая' | 'новые' | 'дождливая' | 'невкусной' | 'неудавшегося' | 'родные' 
    V -> 'играет' | 'была' | 'был' | 'оказалась' | 'растроена' | 'вернулись'
    P -> 'с' | 'в' | 'ввиду'
    O -> 'мячом' | 'замке' | 'спектакля' | 'края'
    OA -> 'сладостей' 
    AD -> 'сегодня' | 'вчера'
""")

def tokenize(text):
    from nltk.tokenize import word_tokenize
    tokenized_text = word_tokenize(text)
    punctuations = '@#!?+&*[]-%.:/();$=><|{}^' + "'`" + '_'
    cleaned_tokens = []

    for token in tokenized_text:
        cleaned_token = token
        for p in punctuations:
            cleaned_token = cleaned_token.replace(p, '')
        if cleaned_token and cleaned_token not in punctuations:
            cleaned_tokens.append(cleaned_token.lower())

    return cleaned_tokens

def get_pos_morphy(word):
    parsed = morph.parse(word)[0]
    pos = parsed.tag.POS

    pos_mapping = {
        'NOUN': 'СУЩ',
        'ADJF': 'ПРИЛ',
        'ADJS': 'ПРИЛ',
        'VERB': 'ГЛАГ',
        'INFN': 'ГЛАГ',
        'PRTF': 'ПРИЧ',
        'PRTS': 'ПРИЧ',
        'GRND': 'ДЕЕП',
        'NUMR': 'ЧИСЛ',
        'ADVB': 'НАР',
        'NPRO': 'МЕСТ',
        'PREP': 'ПРЕД',
        'CONJ': 'СОЮЗ',
        'PRCL': 'ЧАСТ',
        'INTJ': 'МЕЖД'
    }

    return pos_mapping.get(pos, 'НЕОПР')

def add_pos_to_tree(tree, tokens):
    if isinstance(tree, Tree):
        new_children = []
        for child in tree:
            if isinstance(child, Tree):
                new_children.append(add_pos_to_tree(child, tokens))
            else:
                pos = get_pos_morphy(child)
                pos_tree = Tree(f'{pos}', [child])
                new_children.append(pos_tree)
        return Tree(tree.label(), new_children)
    else:
        return tree

def parse_sentence_RD(sentence, grammar):
    tokens = tokenize(sentence)
    parser = RecursiveDescentParser(grammar)
    trees = list(parser.parse(tokens))
    return trees, tokens

def parse_sentence_SR(sentence, grammar):
    tokens = tokenize(sentence)
    parser = ShiftReduceParser(grammar)
    trees = list(parser.parse(tokens))
    return trees, tokens

def parse_sentence_C(sentence, grammar):
    tokens = tokenize(sentence)
    parser = ChartParser(grammar)
    trees = list(parser.parse(tokens))
    return trees, tokens

def visualize_tree(tree):
    tree.pretty_print()

print("Грамматика 1:")

for i, sentence in enumerate(sentences):
    print()
    print(f"Предложение {i + 1}:")
    print("-" * 50)

    trees, tokens = parse_sentence_RD(sentence, grammar_1)

    if trees:
        print(f"Найдено деревьев: {len(trees)}")
        for j, tree in enumerate(trees):
            print(f"\nДерево {j + 1} (с частями речи):")
            tree_with_pos = add_pos_to_tree(tree, tokens)
            visualize_tree(tree_with_pos)
    else:
        print("Деревья не найдены")
        print(f"Токены: {tokens}")


def move_before_verb_to_end(sentence, verbs):
    words = sentence.replace('.', '').replace('!', '').replace('?', '').split()
    verb_index = None
    for i, w in enumerate(words):
        if w.lower() in verbs:
            verb_index = i
            break
    if verb_index is not None and verb_index > 0:
        before = words[:verb_index]
        after = words[verb_index:]
        new_sentence = ' '.join(after + before) + sentence[-1]
        return new_sentence
    else:
        return sentence


verbs = ["играет", "была", "был", "оказалась", "растроена", "вернулись"]
modified_sentences = [move_before_verb_to_end(s, verbs) for s in sentences]

print("\n\nГрамматика 2:")


def rearrange_tree_with_verb_on_top(tree):
    if isinstance(tree, Tree):
        verb_subtree = None
        other_children = []
        for child in tree:
            if isinstance(child, Tree) and child.label() == "V":
                verb_subtree = child
            else:
                other_children.append(child)
        if verb_subtree:
            return Tree(verb_subtree[0], other_children)
        else:
            return Tree(tree.label(), [rearrange_tree_with_verb_on_top(c) for c in tree])
    else:
        return tree

for i, sentence in enumerate(modified_sentences):
    print()
    print(f"Предложение {i + 1}:")
    print("-" * 50)

    trees, tokens = parse_sentence_RD(sentence, grammar_2)

    if trees:
        print(f"Найдено деревьев: {len(trees)}")
        for j, tree in enumerate(trees):
            new_tree = rearrange_tree_with_verb_on_top(tree)
            tree_with_pos = add_pos_to_tree(new_tree, tokens)
            print(f"\nДерево {j + 1} (с частями речи):")
            visualize_tree(tree_with_pos)
    else:
        print("Деревья не найдены")
        print(f"Токены: {tokens}")
