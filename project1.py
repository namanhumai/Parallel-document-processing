from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableParallel

load_dotenv()

model1 = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

model2 = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text \n {text}",
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template="Generate 5 short question answers from following text \n {text}",
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the provided notes and quiz into the single document \n notes -> {notes} and quiz -> {quiz}',
    input_variables=['notes','quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes':prompt1 | model1 | parser,
    'quiz':prompt2 | model2 | parser
})

merge_chain = prompt3 | model1 | parser 

chain = parallel_chain | merge_chain

main_text = """
About ROHIT
An elegant and flamboyant batter, Rohit Sharma is one of India's premier batters who has endeared the cricket world with his elegance, timing and big hitting prowess.

Popularly known as the 'Hitman' who can destroy the best of the bowling attacks, Rohit Sharma is a record-breaker and one of the finest captains in world cricket.

He got off to a good start in his international career with crucial contributions in the T20 World Cup in 2007 and the CB Series in Australia. He almost made his Test debut in 2010 against South Africa but he injured himself on the morning of the Test match; Rohit would then have to wait for three more years to finally represent India in whites. When the chance arrived to represent India in the Whites, the Mumbai batter grabbed it with both hands and scored 288 runs from two Tests in his debut series, against West Indies in 2013, including a century on debut, finishing as the Player of the Series in what happened to be the great Sachin Tendulkar's farewell series.

One of the biggest turning points of his career arrived in 2012 when he was then promoted to open the innings, a move that proved to be a masterstroke as he transformed himself into a record-breaker. It was a move which helped him in Tests as well as he scored centuries in three out of his first four innings as an opener. Hundreds turned into 'Daddy Hundreds' in white-ball cricket. He's scored the most double hundreds in ODIs - 3. He's hit the most sixes in ODIs and holds the record for scoring most centuries in a single edition of the ODI World Cup - 5, in 2019 World Cup 2023 ODIworld cup where India won the world cup with no losses at any match leaving final against Australia. AS well as Rohit was the highest run scorer in 2023 ODI world cup and same goes for 2024 t20 wc where Rohit was the second highest run scorer , not to mention that he was highest run scoring captain in both tournaments.


A calm, composed and an astute leader, Rohit has led the Indian Team to the final of the ICC Men’s Cricket World Cup 2023 and WTC 2023.Also Rohit has been the most successful captain in the Indian Premier League (IPL) history, leading Mumbai Indians to five IPL titles in 2013, 2015, 2017, 2019 and 2020.As well as made India win 2024 T20 world cup with no losses at any match and the case was same for 2023 ODIworld cup where India won the world cup with no losses at any match leaving final against Australia. AS well as Rohit was the second higest run scorer in 2023 ODI worl
"""

final_result = chain.invoke({'text':main_text})

print(final_result)

# chain.get_graph().print_ascii()

