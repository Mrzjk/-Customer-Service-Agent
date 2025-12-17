from tavily import TavilyClient

tavily_client = TavilyClient(api_key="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")
response = tavily_client.search(query="妙界按摩产品和其他产品的优势?",max_results=3,search_depth="advanced")
print(len(response))
print(response)
