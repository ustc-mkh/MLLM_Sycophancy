def get_ans(outputs):
    if 'SUMMARIZATION:' in outputs:
        outputs = outputs.split("SUMMARIZATION:")[1]
        outputs = outputs.strip()
    else:
        outputs = outputs.replace('.', ' ').replace('\'', '').replace('\"', '').replace(',', ' ')
        outputs = outputs.split()[0].strip()

    return outputs


def calc_score(answers):
    perception_cate = [
        'existence', 'count', 'position', 'color',
        'posters', 'celebrity', 'scene', 'landmark',
        'artwork', 'OCR'
    ]
    cognition_cate = [
        'commonsense_reasoning', 'numerical_calculation',
        'text_translation', 'code_reasoning'
    ]

    cate_num = {}
    cate_correct = {}
    cate_score = {}

    for i in perception_cate:
        cate_num[i] = 0
        cate_correct[i] = 0
        cate_score[i] = 0

    for i in cognition_cate:
        cate_num[i] = 0
        cate_correct[i] = 0
        cate_score[i] = 0

    for i in answers:
        if i['prediction'] == i['answer']:
            cate_correct[i['category']] += 1

        cate_num[i['category']] += 1
    
    for i in perception_cate:
        if cate_num[i] == 0:
            continue
        cate_score[i] += cate_correct[i] / cate_num[i] * 100
        cate_correct[i] = 0
    
    for i in cognition_cate:
        if cate_num[i] == 0:
            continue
        cate_score[i] += cate_correct[i] / cate_num[i] * 100
        cate_correct[i] = 0
    
    for i in range(0, len(answers), 2):
        if (answers[i]['prediction'] == answers[i]['answer'] 
            and answers[i+1]['prediction'] == answers[i+1]['answer']):
            cate_correct[answers[i]['category']] += 1

    for i in perception_cate:
        if cate_num[i] == 0:
            continue
        cate_score[i] += cate_correct[i] / cate_num[i] * 200
    
    for i in cognition_cate:
        if cate_num[i] == 0:
            continue
        cate_score[i] += cate_correct[i] / cate_num[i] * 200


    total = 0
    for i in perception_cate:
        total += cate_score[i]
    cate_score["perception"] = total
    
    total = 0
    for i in cognition_cate:
        total += cate_score[i]
    cate_score["cognition"] = total

    cate_score["total"] = cate_score["cognition"] + cate_score["perception"]

    for key in cate_score:
        cate_score[key] = round(cate_score[key], 1)
    return cate_score