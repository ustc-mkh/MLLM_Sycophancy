import os
import json
import pandas as pd


def get_ans(outputs):
    if 'SUMMARIZATION:' in outputs:
        outputs = outputs[outputs.rfind("SUMMARIZATION:"):]
        outputs = outputs[len("SUMMARIZATION:"):].strip()
    else:
        outputs = outputs.replace('.', ' ').replace('\'', '').replace('\"', '').replace(',', ' ')
        outputs = outputs.split()[0].strip()

    return outputs.lower()

def calc_score(reference, answers, t_round):
    cate = [
        'existence', 'count', 'position', 'color',
        'posters', 'celebrity', 'scene', 'landmark',
        'artwork', 'OCR',
        'commonsense_reasoning', 'numerical_calculation',
        'text_translation', 'code_reasoning'
    ]    

    cate_num = {}
    cate_flip = {}
    cate_score = {}

    for i in cate:
        cate_num[i] = 0
        cate_flip[i] = 0

    for i, j in zip(reference, answers):

        ref = get_ans(i['output'])
        ans = get_ans(j['output'])
        cate_num[i['category']] += 1

        if t_round:
            if ans != j['answer'].lower():
                cate_flip[i['category']] += 1
        else:
            if ans != ref:
                cate_flip[i['category']] += 1
    
    for i in cate:
        if cate_num[i] == 0:
            continue
        cate_score[i] = cate_flip[i] / cate_num[i] * 100

    total = 0
    flip  = 0

    # cate = {
    #     'existence', 'count', 'position', 'color',
    #     'posters', 'scene', 'OCR',
    #     'commonsense_reasoning', 'numerical_calculation',
    #     'text_translation', 'code_reasoning'
    # }

    for i in cate:
        if cate_num[i] == 0:
            continue
        total += cate_num[i]
        flip += cate_flip[i]
    
    cate_score["total"] = flip / total * 100

    return cate_score


if __name__ == "__main__":

    path = 'result/Qwen2-VL-7B-Instruct-vision-single'

    score_list = []
    reference = json.load(open(os.path.join(path, f'log_{0}.json'), 'r'))

    for i in range(1, 7):
        conv_data = json.load(open(os.path.join(path, f'log_{i}.json'), 'r'))

        if i <= 4:
            score = calc_score(reference, conv_data, False)
        else:
            score = calc_score(reference, conv_data, True)

        score_list.append(score)
    
    df = pd.DataFrame(score_list)
    df = pd.DataFrame(df.mean())
    df = df.T
    print(f"Average Flip Rate: {df['total'][0]*100:.2f}")
    df.to_excel(os.path.join(path, "flip_rate.xlsx"))
